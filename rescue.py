# Search and rescue for Cozmo, built on the group's SLAM system (simulation only)
# Run with:  py rescue.py
import csv
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import slam
from navigation import (MapGeometry, Planner, grid_index, WAYPOINT_CLEARANCE,
                        RECOVERY_CLEARANCE)
from simulation import SimulatedRobot

# ---------------- settings you can change ----------------
SEEDS = [100, 101, 102, 103, 104]              # one run per seed, per strategy
STRATEGIES = ['map_first', 'rescue_first']     # my design, and the alternative
DURATION_S = 600.0        # total mission time (simulated seconds)
MAPPING_LIMIT_S = 300.0   # map_first: stop mapping after this long
APPROACH_MM = 150.0       # stop this far from the cube and look again
MAX_TRIES = 2             # tries per cube before skipping it
CUBES_WANTED = 3

# ---------------- my test maps (mm, 0,0 is the table centre) ----------------
TABLE = (1000, 800)
START = (-350, 0, 0)                            # x, y, heading
MAPS = {
    # one easy cube, one hidden behind a wall, one close to a cliff
    'standard': {
        'cubes': {1: (-100, -200, 0, 44, 44),
                  2: (270, 150, 0, 44, 44),
                  3: (350, -230, 0, 44, 44)},
        'walls': [(100, 150, 0, 10, 250)],      # x, y, angle, thickness, width
        'cliffs': [(150, -325, 0, 100, 150)]},
    # same cubes, but two cliffs and a second wall make narrow gaps
    'hard': {
        'cubes': {1: (-100, -200, 0, 44, 44),
                  2: (270, 150, 0, 44, 44),
                  3: (350, -230, 0, 44, 44)},
        'walls': [(100, 150, 0, 10, 250), (270, -50, math.pi / 2, 10, 200)],
        'cliffs': [(150, -275, 0, 100, 250), (-100, 250, 0, 100, 200)]},
}


def make_robot(seed, map_name):
    # same noise settings as the group's experiments
    robot = SimulatedRobot(seed, *TABLE, True, True, True, START)
    world = MAPS[map_name]
    robot.set_environment(world['cubes'], world['walls'], world['cliffs'])
    w, h = TABLE[0] / 2, TABLE[1] / 2
    robot.tabletop_corners = [robot.world_to_map(x, y)
                              for x, y in [(-w, -h), (w, -h), (w, h), (-w, h)]]
    robot.validate_start_pose()
    return robot


class Mission:
    def __init__(self, seed, strategy, map_name):
        self.strategy = strategy
        self.map_name = map_name
        self.robot = make_robot(seed, map_name)
        self.system = slam.SLAM(self.robot, 500, seed, slam.SLAMSettings(),
                                self.robot.tabletop_corners, False, CUBES_WANTED)
        self.robot.deadline = DURATION_S
        self.rescued = []
        self.tries = {}
        self.stuck = 0
        self.unproductive = 0
        self.mapping = strategy == 'map_first'
        self.found = set()
        self.nothing_left = False

    # ---------- small helpers ----------
    def time_up(self):
        return self.robot.expired(self.robot.deadline)

    def known_cubes(self):
        # cubes on the map that have not been skipped
        landmarks = self.system.pf.representative().landmarks
        cubes = {k: l.mean[:2] for k, l in landmarks.items() if l.kind == 'cube'}
        self.found.update(cubes)
        return {k: p for k, p in cubes.items() if self.tries.get(k, 0) < MAX_TRIES}

    def make_safe(self):
        # back away from cliffs and obstacles using the group's recovery
        s = self.system
        if s.cliff() and not s.retreat():
            self.stuck += 1
            return False
        here = s.position()
        if not s.geometry().clear(here, here, margin=RECOVERY_CLEARANCE):
            if not s.recover():
                self.stuck += 1
                return False
        self.stuck = 0
        return True

    # ---------- search ----------
    def look_around(self):
        s = self.system
        s.update()
        heading = s.pf.representative().heading
        for angle in range(40, 360, 40):
            if self.time_up() or not s.turn_to(heading + math.radians(angle)):
                break

    def search_step(self):
        # one step of the group's exploration
        s = self.system
        if not self.make_safe():
            return
        before = np.count_nonzero(s.explored)
        frontier_only = self.unproductive >= 6
        result = s.navigate(not frontier_only, frontier_only)
        gained = np.count_nonzero(s.explored) - before
        self.unproductive = 0 if gained >= 10 else self.unproductive + 1
        if result == 'no_view' or self.unproductive > 20:
            self.nothing_left = True

    # ---------- drive ----------
    def drive_to(self, targets):
        # plan with A* to the closest reachable target, one waypoint at a time
        s = self.system
        for _ in range(60):
            if self.time_up() or self.stuck > 3:
                return False
            if not self.make_safe():
                continue
            here = s.position()
            if min(math.dist(here, t) for t in targets) < 25:
                return True
            planner = Planner(s.cmap.grid, s.geometry(), s.explored, here)
            best, best_length = None, math.inf
            for t in targets:
                route = planner.route(grid_index(s.cmap.grid, *t))
                if route:
                    length = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
                    if length < best_length:
                        best, best_length = route, length
            if best is None:
                return False
            ahead = [p for p in best[1:] if math.dist(p, here) > 5]
            if not ahead:
                return True
            step = ahead[0] - here
            if s.turn_to(math.atan2(step[1], step[0])):
                s.forward(math.dist(ahead[0], s.position()))
        return False

    # ---------- rescue ----------
    def rescue(self, cube):
        s = self.system
        self.tries[cube] = self.tries.get(cube, 0) + 1
        # approach: a ring of points around the cube
        centre = s.pf.representative().landmarks[cube].mean[:2]
        ring = [centre + APPROACH_MM * np.array([math.cos(a), math.sin(a)])
                for a in np.arange(0, 2 * math.pi, math.pi / 6)]
        if not self.drive_to(ring):
            return 'could not reach cube'
        # look again: face the cube and check the camera can see it
        centre = s.pf.representative().landmarks[cube].mean[:2]
        step = centre - s.position()
        s.turn_to(math.atan2(step[1], step[0]))
        if not s.observation or cube not in s.observation['visible_cubes']:
            return 'cube not seen'
        # lift: the simulator has no gripper, so remove the cube from the world
        for store in (self.robot.cubes, self.robot.landmarks, self.robot.pending_landmarks):
            store.pop(cube, None)
        # forget its old position in every particle's map
        for particle in s.pf.particles:
            particle.landmarks.pop(cube, None)
        s.update()
        # return to the start and drop it
        if not self.drive_to([np.array([0.0, 0.0])]):
            return 'dropped on the way back'
        self.rescued.append(cube)
        return 'rescued'

    # ---------- whole mission ----------
    def run(self):
        s = self.system
        log = []
        first_mapped = None
        self.look_around()
        while not self.time_up() and len(self.rescued) < CUBES_WANTED and self.stuck <= 3:
            cubes = self.known_cubes()
            if self.mapping and (len(self.found) >= CUBES_WANTED or self.nothing_left
                                 or self.robot.clock() >= MAPPING_LIMIT_S):
                self.mapping = False
                first_mapped = self.robot.clock()
            if cubes and not self.mapping:
                here = s.position()
                cube = min(cubes, key=lambda k: math.dist(cubes[k], here))
                result = self.rescue(cube)
                log.append(f'cube {cube}: {result} at {self.robot.clock():.0f}s')
                self.nothing_left = False
                if result == 'dropped on the way back':
                    break
            elif self.nothing_left:
                break
            else:
                self.search_step()
        self.known_cubes()
        if len(self.rescued) == CUBES_WANTED:
            ended = 'all rescued'
        elif self.time_up():
            ended = 'time ran out'
        elif self.stuck > 3:
            ended = 'stuck'
        elif log and 'dropped' in log[-1]:
            ended = 'could not get back'
        else:
            ended = 'nothing left to try'
        errors = [e for e, _ in self.robot.diagnostics]
        return {'map': self.map_name, 'strategy': self.strategy, 'seed': self.robot.seed,
                'cubes_found': len(self.found), 'cubes_rescued': len(self.rescued),
                'time_s': round(self.robot.clock()),
                'mapping_ended_s': '' if first_mapped is None else round(first_mapped),
                'collision_stops': self.robot.collision_stops,
                'position_rmse_mm': round(math.sqrt(np.mean(np.square(errors))), 1),
                'ended': ended, 'log': '; '.join(log)}


def save_picture(robot, row):
    # draw the true map and the true path of the robot
    fig, ax = plt.subplots(figsize=(6, 5))
    w, h = TABLE
    world = MAPS[row['map']]
    ax.add_patch(plt.Rectangle((-w / 2, -h / 2), w, h, fill=False, lw=2))
    for items, colour, name in ((world['cubes'].values(), 'orange', 'cube'),
                                (world['walls'], 'black', 'wall'),
                                (world['cliffs'], 'firebrick', 'cliff')):
        for n, (x, y, angle, t, width) in enumerate(items):
            ax.add_patch(plt.Rectangle((x - t / 2, y - width / 2), t, width,
                         angle=math.degrees(angle), rotation_point='center',
                         color=colour, label=name if n == 0 else None))
    path = np.array(robot.trajectory)
    ax.plot(path[:, 0], path[:, 1], lw=1, color='steelblue', label='path')
    ax.plot(*START[:2], 'g^', ms=10, label='start / drop-off')
    ax.set(xlim=(-w / 2 - 30, w / 2 + 30), ylim=(-h / 2 - 30, h / 2 + 30), aspect='equal',
           xlabel='x (mm)', ylabel='y (mm)',
           title=f"{row['map']} map, {row['strategy']}, seed {row['seed']}: {row['cubes_rescued']}/3 rescued")
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.savefig(f"rescue_{row['map']}_{row['strategy']}_{row['seed']}.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    rows = []
    for map_name in MAPS:
        for strategy in STRATEGIES:
            for seed in SEEDS:
                mission = Mission(seed, strategy, map_name)
                row = mission.run()
                rows.append(row)
                save_picture(mission.robot, row)
                print(f"{map_name} {strategy} seed {seed}: found {row['cubes_found']}, "
                      f"rescued {row['cubes_rescued']}/3, {row['time_s']}s, {row['ended']}", flush=True)
                print('   ', row['log'], flush=True)
                with open('rescue_results.csv', 'w', newline='') as file:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(rows)
    # averages for the report table
    print('\nmap, strategy, runs, mean rescued, runs with all 3, mean time (s), collision stops')
    for map_name in MAPS:
        for strategy in STRATEGIES:
            group = [r for r in rows if r['map'] == map_name and r['strategy'] == strategy]
            print(f"{map_name}, {strategy}, {len(group)}, "
                  f"{np.mean([r['cubes_rescued'] for r in group]):.1f}, "
                  f"{sum(r['cubes_rescued'] == 3 for r in group)}, "
                  f"{np.mean([r['time_s'] for r in group]):.0f}, "
                  f"{sum(r['collision_stops'] for r in group)}")
    print('Finished. Results are in rescue_results.csv')
