# fixed-map navigation tests using the new continuous geometry
import math
import time

import numpy as np

from localisation import wrap
from navigation import Planner, simplify, grid_index, WAYPOINT_CLEARANCE
from test_environments import environment

# test settings
MAX_ATTEMPTS = 100
GOAL_TOLERANCE_MM = 30
WAYPOINT_TOLERANCE_MM = 5
MIN_MOTION_MM = 1


def length(path):
    if not path:
        return math.nan
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def plan(grid, start, goal, method, search_counts=None):
    geometry = grid.geometry
    goal_cell = grid_index(grid, *goal)
    planner = Planner(grid, geometry, np.ones_like(grid.gridData, dtype=bool), start, search_counts)
    if (goal_cell is None or not geometry.clear(goal, goal, margin=WAYPOINT_CLEARANCE)):
        return None, math.nan
    points = planner.route(goal_cell, simplified=False, heuristic=method != 'dijkstra')
    if points is None:
        return None, math.nan
    # record the grid route length before adding the exact goal or simplifying
    raw = length(points[1:])
    points.append(np.asarray(goal))
    if method == 'simplified':
        points = simplify(points, geometry.clear)
    if (not points or any(not geometry.clear(a, b) for a, b in zip(points, points[1:]))
            or any(not geometry.clear(p, p, margin=WAYPOINT_CLEARANCE) for p in points)):
        return None, raw
    return points, raw


def run(seed, scenario, method, width, table_width_mm, table_height_mm, motion_noise, odometry_noise, measurement_noise):
    robot, grid, goal = environment(scenario, seed, table_width_mm, table_height_mm, motion_noise, odometry_noise, measurement_noise, width)
    # use dijkstra as the reference for grid route cost and reachability
    reference, reference_cost = plan(grid, (robot.x, robot.y), goal, 'dijkstra')
    search_counts = dict(astar_expanded_states=0)
    planning, raw, status = 0.0, math.nan, 'limit'
    for attempt in range(MAX_ATTEMPTS):
        # replan from the actual simulated pose after each movement
        origin = np.array([robot.x, robot.y])
        if math.dist(origin, goal) <= GOAL_TOLERANCE_MM:
            status = 'goal'
            break
        start = time.perf_counter()
        path, cost = plan(grid, origin, goal, method, search_counts)
        planning += time.perf_counter() - start
        if attempt == 0:
            raw = cost
        if path is None:
            status = 'no_path'
            break
        waypoint = None
        for point in path[1:]:
            if math.dist(point, origin) > WAYPOINT_TOLERANCE_MM:
                waypoint = point
                break
        if waypoint is None:
            status = 'goal'
            break
        delta = waypoint - origin
        requested = wrap(math.atan2(delta[1], delta[0]) - robot.heading)
        robot.turn(requested)
        distance = math.dist(origin, waypoint)
        end = origin + distance * np.array([math.cos(robot.heading), math.sin(robot.heading)])
        segment_clear = grid.geometry.clear(origin, end)
        endpoint_clear = grid.geometry.clear(end, end, margin=WAYPOINT_CLEARANCE) if segment_clear else None
        if not segment_clear or not endpoint_clear:
            status = 'clearance_stop'
            break
        before = robot.collision_stops
        actual = robot.drive(distance)
        if robot.collision_stops > before:
            status = 'collision'
            break
        if actual < MIN_MOTION_MM:
            status = 'hazard_stop'
            break
    result = dict(
        seed=seed, scenario=scenario, width=width, method=method,
        reachable=int(reference is not None), status=status,
        error_mm=math.dist((robot.x, robot.y), goal), raw_mm=raw,
        reference_mm=reference_cost, distance_mm=robot.distance_mm,
        planning_time_s=planning, estimated_motion_time_s=robot.motion_time_s,
        collision_stops=robot.collision_stops, **search_counts
    )
    return result, robot.trajectory
