# physical and simulated motion model tests
import csv
import math
import time
from pathlib import Path
from statistics import mean, stdev

import cozmo

from slam import CozmoRobotAdapter
from simulation import SimulatedRobot
from localisation import (TURN_BASE_STD_DEG, TURN_NOISE_FACTOR,
    DISTANCE_BASE_STD_MM, DISTANCE_NOISE_FACTOR)

# experiment settings
turn_angles = [10, -10, 40, -40, 90, -90, 160, -160]
translation_distances = [25, 50, 100, 200, 300, -50]
repetitions = 10
use_simulation = True
seed = 46
table_width_mm = 1000
table_height_mm = 1000
motion_noise = True
odometry_noise = True
measurement_noise = False

# controller settings
controller_settings = {
    'speed_mmps': 60.0,
    'turn_max_speed': 45.0,
    'acceleration': 200.0,
    'sample_interval': 0.025,
}
output = Path(__file__).resolve().parent / 'results' / 'motion_model_results.csv'


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def snapshot(robot):
    pose = robot.pose
    if not pose.is_valid:
        raise RuntimeError('Invalid SDK pose')
    return (pose.position.x, pose.position.y,
        pose.rotation.angle_z.radians, pose.origin_id)


def sdk_motion(start, finish):
    # reject pose differences across SDK coordinate frame changes
    if start[3] != finish[3]:
        raise RuntimeError('SDK pose origin changed during trial')
    delta_x = finish[0] - start[0]
    delta_y = finish[1] - start[1]
    # project displacement onto the initial forward axis
    forward = delta_x * math.cos(start[2]) + delta_y * math.sin(start[2])
    return forward, math.degrees(wrap(finish[2] - start[2]))


def measured_value(prompt):
    while True:
        try:
            value = float(input(prompt))
            if math.isfinite(value):
                return value
        except ValueError:
            pass


def execute_motion(adapter, motion, target):
    if motion == 'turn':
        return math.degrees(adapter.turn(math.radians(target)))
    if target > 0:
        return adapter.drive(target)
    return -adapter.reverse(abs(target))


def simulated_trial(adapter, motion, target):
    # reset ground truth without resetting the random number generator
    adapter.x, adapter.y, adapter.heading = adapter.start_pose
    adapter.validate_start_pose()
    if adapter.cliff_detected():
        raise RuntimeError('Cliff detected before trial')
    start = (adapter.x, adapter.y, adapter.heading, 0)
    start_time = adapter.clock()
    adapter.deadline = start_time + 60
    odometry = execute_motion(adapter, motion, target)
    duration = adapter.clock() - start_time
    if adapter.motion_stop != 'completed':
        raise RuntimeError('Simulated motion stopped: ' + adapter.motion_stop)
    finish = (adapter.x, adapter.y, adapter.heading, 0)
    forward, heading = sdk_motion(start, finish)
    actual = heading if motion == 'turn' else forward
    # the simulator does not provide an independent SDK pose estimate
    return odometry, None, actual, duration


def physical_trial(adapter, motion, target, trial):
    # reset the robot and measure its starting pose
    robot = adapter.robot
    input(f'{motion}: {target}, trial {trial}/{repetitions}. Reset robot on clear level floor, then press enter: ')
    time.sleep(0.5)
    adapter._safe()
    if robot.is_cliff_detected:
        raise RuntimeError('Cliff detected before trial')
    start = snapshot(robot)

    # execute the movement and record integrated odometry
    adapter.deadline = time.monotonic() + 60
    start_time = time.monotonic()
    try:
        odometry = execute_motion(adapter, motion, target)
    finally:
        robot.stop_all_motors()
    duration = time.monotonic() - start_time

    # compare odometry with SDK pose and physical measurements
    time.sleep(0.5)
    forward, heading = sdk_motion(start, snapshot(robot))
    if motion == 'turn':
        sdk = heading
        actual = measured_value('Actual signed turn (degrees, anticlockwise positive): ')
    else:
        sdk = forward
        actual = measured_value('Actual signed forward displacement (mm, reverse negative): ')

    return odometry, sdk, actual, duration


def run_trial(adapter, motion, target, trial):
    simulated = isinstance(adapter, SimulatedRobot)
    if simulated:
        odometry, sdk, actual, duration = simulated_trial(adapter, motion, target)
    else:
        odometry, sdk, actual, duration = physical_trial(adapter, motion, target, trial)
    if motion == 'turn':
        model_std = math.hypot(TURN_BASE_STD_DEG, TURN_NOISE_FACTOR * abs(odometry))
    else:
        model_std = math.hypot(DISTANCE_BASE_STD_MM, DISTANCE_NOISE_FACTOR * abs(odometry))
    odometry_error = odometry - actual
    return {
        'motion': motion,
        'trial': trial,
        'target': target,
        'odometry': odometry,
        'sdk': sdk,
        'actual': actual,
        'odometry_error': odometry_error,
        'sdk_error': None if sdk is None else sdk - actual,
        'execution_error': actual - target,
        'model_std': model_std,
        'normalised_error': odometry_error / model_std,
        'within_95': int(abs(odometry_error) <= 1.96 * model_std),
        'duration_s': duration,
    }


def summarise_trials(motion, target, results):
    summary = {'motion': motion, 'target': target, 'trials': len(results)}
    for error_type in ['odometry_error', 'sdk_error', 'execution_error']:
        errors = [result[error_type] for result in results if result[error_type] is not None]
        if not errors:
            for statistic in ['bias', 'std', 'rmse']:
                summary[error_type + '_' + statistic] = None
            continue
        summary[error_type + '_bias'] = mean(errors)
        summary[error_type + '_std'] = stdev(errors) if len(errors) > 1 else float('nan')
        summary[error_type + '_rmse'] = math.sqrt(mean([error ** 2 for error in errors]))
    summary['mean_model_std'] = mean([result['model_std'] for result in results])
    summary['mean_duration_s'] = mean([result['duration_s'] for result in results])
    summary['coverage_95_percent'] = 100 * mean([result['within_95'] for result in results])
    return summary


def run_motion_tests(adapter):
    # record the actual controller settings
    simulated = isinstance(adapter, SimulatedRobot)
    settings = {name: getattr(adapter, 'drive_max_speed' if name == 'speed_mmps' else name, None)
        for name in controller_settings}
    settings['mode'] = 'simulated' if simulated else 'physical'
    if simulated:
        for name in ['seed', 'width_mm', 'height_mm', 'motion_noise', 'odometry_noise', 'measurement_noise']:
            settings[name] = getattr(adapter, name)

    fields = ['motion', 'trial', 'target', 'odometry', 'sdk', 'actual',
        'odometry_error', 'sdk_error', 'execution_error', 'model_std',
        'normalised_error', 'within_95', 'duration_s']

    # save each trial immediately to a new results file
    output.parent.mkdir(parents=True, exist_ok=True)
    filename = output.with_name(output.stem + '_' + settings['mode'] + '_' + time.strftime('%Y%m%d_%H%M%S') + '.csv')
    summary_filename = filename.with_name(filename.stem + '_summary.csv')
    settings_filename = filename.with_name(filename.stem + '_settings.csv')
    with settings_filename.open('x', newline='') as settings_file:
        settings_writer = csv.DictWriter(settings_file, fieldnames=list(settings))
        settings_writer.writeheader()
        settings_writer.writerow(settings)
    with filename.open('x', newline='') as file, summary_filename.open('x',
        newline='') as summary_file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        summary_writer = None
        for motion, targets in [('turn', turn_angles), ('translate', translation_distances)]:
            for target in targets:
                results = []
                for trial in range(1, repetitions + 1):
                    result = run_trial(adapter, motion, target, trial)
                    writer.writerow(result)
                    file.flush()
                    results.append(result)
                if results:
                    summary = summarise_trials(motion, target, results)
                    if summary_writer is None:
                        summary_writer = csv.DictWriter(summary_file, fieldnames=list(summary))
                        summary_writer.writeheader()
                    summary_writer.writerow(summary)
                    summary_file.flush()


def cozmo_program(robot):
    # prepare the robot and run motion tests
    try:
        robot.set_lift_height(0.0).wait_for_completed()
        robot.set_head_angle(cozmo.util.degrees(0)).wait_for_completed()
        adapter = CozmoRobotAdapter(robot, drive_max_speed=controller_settings['speed_mmps'])
        for name, value in controller_settings.items():
            if name != 'speed_mmps':
                setattr(adapter, name, value)
        run_motion_tests(adapter)
    finally:
        robot.stop_all_motors()


if __name__ == '__main__':
    if use_simulation:
        adapter = SimulatedRobot(seed, table_width_mm, table_height_mm, motion_noise,
            odometry_noise, measurement_noise, speed_mmps=controller_settings['speed_mmps'],
            turn_speed_degps=controller_settings['turn_max_speed'])
        run_motion_tests(adapter)
    else:
        cozmo.run_program(cozmo_program)
