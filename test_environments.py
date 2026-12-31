# test environments
import math

import numpy as np

from cmap import Coord2D, OccupancyGrid
from localisation import Particle, Landmark
from exploration import particle_grid
from navigation import MapGeometry
from simulation import SimulatedRobot


def environment(name, seed, table_width_mm, table_height_mm, motion_noise,
    odometry_noise, measurement_noise, width=150):
    # build the selected test environment and known map
    robot = SimulatedRobot(seed, table_width_mm, table_height_mm, motion_noise,
        odometry_noise, measurement_noise)
    robot.x, robot.y, robot.heading = (-300.0, 0.0, 0.0)
    goal = (300.0, 0.0)
    walls = []
    cubes = {}
    cliffs = []
    if name == 'wall':
        walls = [(0, 0, 0, 10, 300)]
    elif name == 'routes':
        walls = [(0, 80, 0, 10, 300), (180, -150, math.pi / 2, 10, 180)]
    elif name == 'passage':
        length = (table_height_mm - width) / 2
        walls = [(0, (table_height_mm + width) / 4, 0, 10, length), (0,
            -(table_height_mm + width) / 4, 0, 10, length)]
    elif name == 'cliff':
        cliffs = [(0, table_height_mm / 4 - 50, 0, 50, table_height_mm / 2 + 100)]
    elif name == 'blocked':
        walls = [(0, 0, 0, 10, table_height_mm)]
    elif name == 'cube':
        cubes = {1: (300, 0, 0, 44, 44)}
        goal = (200.0, 0.0)
    elif name == 'complex':
        walls = [(-100, 100, 0, 10, 300), (140, -100, 0, 10, 300), (200, 300, math.pi / 2, 10, 200)]
    elif name in ('localisation', 'sparse', 'ambiguous'):
        robot.x, robot.y = (-150.0, -150.0)
        walls = [(180, -150, 0, 10, 100), (50, 180, math.pi / 2, 10, 100), (-380, 50, 0, 10, 100),
            (0, -380, math.pi / 2, 10, 100)]
        if name == 'sparse':
            walls = walls[:1]
        elif name == 'ambiguous':
            walls = [(180, -150, 0, 10, 100), (-180, 150, math.pi, 10, 100)]
    elif name == 'angled':
        walls = [(0, 0, math.pi / 4, 10, 300)]
    elif name != 'open':
        raise ValueError(name)
    robot.set_environment(cubes, walls, cliffs)
    robot.trajectory = [(robot.x, robot.y, robot.heading)]
    # build known map
    cells_x = math.ceil(table_width_mm / 20)
    cells_y = math.ceil(table_height_mm / 20)
    start = Coord2D(-(cells_x - 1) * 10, -(cells_y - 1) * 10)
    grid = OccupancyGrid(start, 20, cells_x, cells_y)
    particle = Particle(0, 0, 0, 1)
    for key, value in robot.landmarks.items():
        if key in robot.walls:
            kind = 'wall'
        else:
            kind = 'cube'
        particle.landmarks[key] = Landmark(
            np.array(value[:3]), np.zeros((3, 3)), kind, value[3:])
    grid.gridData = particle_grid(grid, particle)
    # mark cliffs
    grid.gridData[robot.cliff_cells(grid, include_cell_area=True)] = grid.HOLE
    for index, cliff in enumerate(cliffs):
        particle.landmarks[('cliff',index)] = Landmark(np.array(cliff[:3]),np.zeros((3,3)), 'cliff',cliff[3:])
    boundary = np.array([[-table_width_mm/2,-table_height_mm/2],[table_width_mm/2,-table_height_mm/2],
                         [table_width_mm/2,table_height_mm/2],[-table_width_mm/2,table_height_mm/2]])
    grid.geometry = MapGeometry(particle,boundary)
    return robot, grid, goal


# name, width, height, start, cubes, walls, cliffs, tabletop corners
slam_scenarios = [
    ('open', 800, 600, (-200, -100, 0),
        {
            1: (200, -180, 0, 44, 44),
            2: (-250, 180, math.pi / 4, 44, 44),
            3: (240, 180, math.pi / 2, 44, 44)
        },
        [], [], [(-400, -300), (400, -300), (400, 300), (-400, 300)]),
    ('cluttered', 1200, 1000, (-350, -250, math.pi / 4),
        {
            1: (-300, 250, math.pi / 4, 44, 44),
            2: (100, -250, 0, 44, 44),
            3: (350, 250, math.pi / 2, 44, 44)
        },
        [
            (-150, -100, 0, 10, 180),
            (-250, 100, math.pi / 2, 10, 120),
            (100, 100, 0, 10, 180),
            (250, -150, math.pi / 2, 10, 120),
            (300, 150, math.pi / 4, 10, 120)
        ], [], [(-600, -500), (600, -500), (600, 500), (-600, 500)]),
    ('passage', 1000, 800, (-350, 200, -math.pi / 4),
        {
            1: (-300, -250, 0, 44, 44),
            2: (300, -250, math.pi / 4, 44, 44),
            3: (350, 250, math.pi / 2, 44, 44)
        },
        [(0, -250, 0, 10, 300), (0, 250, 0, 10, 300)], [], [(-500, -400), (500, -400), (500, 400), (-500, 400)]),
    ('cliff', 1000, 800, (-350, -250, math.pi / 2),
        {
            1: (-350, 250, math.pi / 4, 44, 44),
            2: (100, -250, math.pi / 2, 44, 44),
            3: (350, 250, 0, 44, 44)
        },
        [(-100, 250, math.pi / 2, 10, 200), (250, -250, 0, 10, 180)],
        [(-150, -100, 0, 100, 300), (200, 100, math.pi / 2, 100, 300)],
        [(-500, -400), (500, -400), (500, 400), (-500, 400)]),
    ('large', 1600, 1200, (-600, -400, 0),
        {
            1: (-500, 400, math.pi / 4, 44, 44),
            2: (550, -400, math.pi / 2, 44, 44),
            3: (600, 400, -math.pi / 4, 44, 44)
        },
        [
            (-300, -300, 0, 10, 200),
            (-300, -100, 0, 10, 200),
            (-475, 200, math.pi / 2, 10, 150),
            (-325, 200, math.pi / 2, 10, 150),
            (0, -350, math.pi / 2, 10, 200),
            (200, -350, math.pi / 2, 10, 200),
            (100, 100, 0, 10, 200),
            (100, 300, 0, 10, 200),
            (375, 150, math.pi / 2, 10, 150),
            (525, 150, math.pi / 2, 10, 150),
            (500, -200, math.pi / 4, 10, 200)
        ],
        [(-100, 450, math.pi / 2, 100, 200)],
        [(-800, -600), (800, -600), (800, 600), (-800, 600)])
]


def slam_environment(name, seed, motion_noise, odometry_noise, measurement_noise,
    speed_mmps=35.0, turn_speed_degps=45.0, observation_time_s=0.5, start_variant=0):
    # build selected SLAM environment
    for scenario, width, height, pose, cubes, walls, cliffs, corners in slam_scenarios:
        if scenario == name:
            if start_variant == 1:
                pose = (pose[0], pose[1], pose[2] + math.pi / 2)
            elif start_variant == 2:
                pose = (pose[0] + 40, pose[1], pose[2] - math.pi / 4)
            robot = SimulatedRobot(seed, width, height, motion_noise,
                odometry_noise, measurement_noise, pose, speed_mmps,
                turn_speed_degps, observation_time_s)
            robot.set_environment(cubes, walls, cliffs)
            # transform the scenario corners into the initial robot frame
            robot.tabletop_corners = [robot.world_to_map(x, y) for x, y in corners]
            robot.validate_start_pose()
            return robot
    raise ValueError(name)
