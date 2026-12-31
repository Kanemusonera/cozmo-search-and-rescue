# fixed-map localisation tests
import math
import time

import numpy as np

from localisation import ParticleFilter, Particle, measurements, wrap
from test_environments import environment


class FixedMapFilter(ParticleFilter):

    def __init__(self, pose, landmarks, grid, particle_count=500, seed=42, global_pose=False,
        position_std=15, heading_std=8):
        # sample local or global poses on a fixed map
        self.rng = np.random.default_rng(seed)
        self.last_ess = particle_count
        self._retained_representative = None
        self.landmarks = {}
        for landmark_id, landmark in landmarks.items():
            self.landmarks[landmark_id] = np.array(landmark[:3])
        self.particles = []
        if global_pose:
            blocked = grid.geometry.blocked(grid)
            free_cells = np.argwhere(~blocked)
        for _ in range(particle_count):
            if global_pose:
                i, j = free_cells[self.rng.integers(len(free_cells))]
                x = grid.gridStart.x + i * grid.gridStepSize
                y = grid.gridStart.y + j * grid.gridStepSize
                heading = self.rng.uniform(-math.pi, math.pi)
            else:
                x, y = np.array(pose[:2]) + self.rng.normal(0, position_std, 2)
                heading = wrap(pose[2] + self.rng.normal(0, math.radians(heading_std)))
            self.particles.append(Particle(x, y, heading, 1 / particle_count))

    def sensor_update(self, observation):
        self._retained_representative = None
        records = measurements(observation)
        # weight particles using known walls
        poses = np.array([[p.x, p.y, p.heading] for p in self.particles])
        cos_heading = np.cos(poses[:, 2])
        sin_heading = np.sin(poses[:, 2])
        logs = np.log(np.maximum([p.weight for p in self.particles], 1e-300))
        for landmark_id, kind, dimensions, observation_pose, covariance in records:
            if landmark_id not in self.landmarks or kind != 'wall':
                continue
            delta = self.landmarks[landmark_id] - poses
            # predict relative wall pose
            predicted_x = cos_heading * delta[:, 0] + sin_heading * delta[:, 1]
            predicted_y = -sin_heading * delta[:, 0] + cos_heading * delta[:, 1]
            predicted = np.column_stack((predicted_x, predicted_y, wrap(delta[:, 2])))
            error = observation_pose - predicted
            error[:, 2] = wrap(error[:, 2])
            # calculate log likelihood
            inverse_covariance = np.linalg.inv(covariance)
            squared_distance = np.einsum('ni,ij,nj->n', error, inverse_covariance, error)
            normalisation = np.linalg.slogdet(covariance)[1] + 3 * math.log(2 * math.pi)
            logs += np.maximum(-40, -0.5 * (squared_distance + normalisation))
        weights = np.exp(logs - logs.max())
        weights /= weights.sum()
        for particle, weight in zip(self.particles, weights):
            particle.weight = float(weight)
        self.last_ess = self.effective_sample_size()
        if self.last_ess < len(weights) / 2:
            self.resample()

    def statistics(self):
        # calculate weighted position mean and covariance
        xy = np.array([[p.x, p.y] for p in self.particles])
        w = np.array([p.weight for p in self.particles])
        centre = np.average(xy, axis=0, weights=w)
        delta = xy - centre
        covariance = (delta * w[:, None]).T @ delta
        return (centre, covariance)


def replay(seed, scenario, table_width_mm, table_height_mm, motion_noise,
    odometry_noise, measurement_noise, increment_deg=30.0):
    robot, grid, _ = environment(scenario if scenario in ('sparse', 'ambiguous') else 'localisation', seed, table_width_mm, table_height_mm,
        motion_noise, odometry_noise, measurement_noise)
    # record shared observations
    events = []
    commands = [(0, 0)]
    if scenario in ('global', 'offset', 'stationary', 'sparse', 'ambiguous'):
        commands += [(math.radians(increment_deg), 0)] * math.ceil(360 / increment_deg)
    if scenario != 'stationary':
        commands += ([(0, 50)] * 6 + [(math.pi / 2, 0)]) * 4
    for turn, distance in commands:
        measured_turn = 0
        measured_distance = 0
        if turn:
            measured_turn = robot.turn(turn)
        if distance:
            measured_distance = robot.drive(distance)
        observation = robot.observe()
        truth = (robot.x, robot.y, robot.heading)
        events.append((measured_turn, measured_distance, observation, truth))
    return (robot.landmarks, grid, events)


def run(seed, scenario, particle_count, data):
    # evaluate localisation using recorded observations
    landmarks, grid, events = data
    initial = events[0][3]
    if scenario == 'offset':
        initial = (initial[0] + 100, initial[1] + 50, initial[2] + math.pi / 4)
    global_pose = scenario in ('global', 'ambiguous')
    position_std = 15
    heading_std = 8
    if scenario == 'offset':
        position_std = 100
        heading_std = 45
    particle_filter = FixedMapFilter(initial, landmarks, grid, particle_count, seed,
        global_pose, position_std, heading_std)
    rows = []
    odometry = np.array(initial, dtype=float)
    for step, (turn, distance, observation, truth) in enumerate(events):
        odometry[2] = wrap(odometry[2] + turn)
        odometry[:2] += distance * np.array([math.cos(odometry[2]), math.sin(odometry[2])])
        start = time.perf_counter()
        particle_filter.motion_update(turn, distance)
        particle_filter.sensor_update(observation)
        pose = particle_filter.estimate()
        update_ms = (time.perf_counter() - start) * 1000
        centre, covariance = particle_filter.statistics()
        delta = np.array(truth[:2]) - centre
        # check 95% ellipse coverage
        coverage = float(delta @ np.linalg.solve(covariance + np.eye(2) * 1e-06, delta)) <= 5.991
        rows.append({
            'seed': seed,
            'scenario': scenario,
            'particle_count': particle_count,
            'step': step,
            'true_x': truth[0],
            'true_y': truth[1],
            'true_theta': truth[2],
            'x': pose.x(),
            'y': pose.y(),
            'theta': pose.angle(),
            'coverage95': int(coverage),
            'cov_xx': covariance[0, 0], 'cov_xy': covariance[0, 1], 'cov_yy': covariance[1, 1],
            'ess': particle_filter.last_ess,
            'odometry_x': odometry[0], 'odometry_y': odometry[1], 'odometry_theta': odometry[2],
            'update_ms': update_ms,
        })
    return rows
