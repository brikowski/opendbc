import math
import subprocess
import sys
import unittest
from collections import deque
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from opendbc.can import CANPacker
from opendbc.can.parser import CANParser
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL, Bus, gen_empty_fingerprint, structs
from opendbc.car.honda.carcontroller import (ODYSSEY_GRADE_GAIN,
                                             ODYSSEY_RESPONSE_COUNTS_PER_ACCEL,
                                             ODYSSEY_RESPONSE_DELAY_FRAMES, ODYSSEY_RESPONSE_MAX_COUNTS, ODYSSEY_RESPONSE_SLEW_COUNTS,
                                             ODYSSEY_ROAD_BRAKE_ENTRY,
                                             CarController, odyssey_brake_release,
                                             OdysseyCoastResponse, OdysseyGasCoastRelease, OdysseyGasResponse,
                                             odyssey_command_domains,
                                             odyssey_creep_brake_accel,
                                             odyssey_grade_gas_accel)
from opendbc.car.honda.values import CAR, CarControllerParams, HondaFlags
from opendbc.car.honda.carstate import CarState
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import DBC
from opendbc.car.lateral import FRICTION_THRESHOLD, get_friction


class TestHondaFingerprint(unittest.TestCase):
  def test_tja_bosch_only(self):
    for car_model in CAR:
      if car_model.config.flags & HondaFlags.BOSCH_TJA_CONTROL:
        assert car_model.config.flags & HondaFlags.BOSCH, "Nidec car found with TJA control"


class TestHondaControllerParams(unittest.TestCase):
  def test_odyssey_gas_map_is_independent_of_other_honda_configuration(self):
    CP = structs.CarParams(carFingerprint=CAR.HONDA_ODYSSEY_5G_MMR)
    params = CarControllerParams(CP)
    for gas_max in (750, 2000):
      with self.subTest(gas_max=gas_max), patch.object(CarControllerParams, 'BOSCH_GAS_LOOKUP_V', [0, gas_max]):
        self.assertEqual(params.BOSCH_GAS_LOOKUP_V, [0, 1600])
        self.assertEqual(CarControllerParams(CP).BOSCH_GAS_LOOKUP_V, [0, 1600])

  def test_odyssey_interface_preserves_other_honda_gas_maps(self):
    other_CP = structs.CarParams(carFingerprint=CAR.HONDA_CIVIC_BOSCH)
    for experimental_long in (False, True):
      with self.subTest(experimental_long=experimental_long), patch.object(CarControllerParams, 'BOSCH_GAS_LOOKUP_V', [0, 2000]):
        other = CarControllerParams(other_CP)
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], experimental_long, False, False)
        controller = CarController({Bus.pt: DBC[CP.carFingerprint][Bus.pt]}, CP)
        self.assertEqual(controller.params.BOSCH_GAS_LOOKUP_V, [0, 1600])
        self.assertEqual(other.BOSCH_GAS_LOOKUP_V, [0, 2000])
        self.assertEqual(CarControllerParams.BOSCH_GAS_LOOKUP_V, [0, 2000])


class TestOdysseySpeed(unittest.TestCase):
  def test_calibrated_speed_across_transmission_wheel_blend(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    self.assertAlmostEqual(CP.wheelSpeedFactor, .993)
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    for wheel_kph, transmission_kph, expected in ((0., 0., 0.), (1.8, 2.88, .7944),
                                               (12.6, 14.4, 3.72375), (21.6, 28.8, 5.958), (112., 115.2, 30.8933333333)):
      for econ in (False, True):
        with self.subTest(wheel=wheel_kph, econ=econ):
          state = CarState(CP)
          parsers = state.get_can_parsers(CP)
          frames = [packer.make_can_msg('WHEEL_SPEEDS', 1, {f'WHEEL_SPEED_{s}': wheel_kph for s in ('FL', 'FR', 'RL', 'RR')}),
                    packer.make_can_msg('ENGINE_DATA', 1, {'XMISSION_SPEED': transmission_kph}),
                    packer.make_can_msg('ECON_STATUS', 1, {'ECON_ON': econ})]
          for frame in range(500):
            parsers[Bus.pt].update([(1_000_000_000 + frame * 10_000_000, frames)])
            result = state.update(parsers)
          self.assertAlmostEqual(result.vEgoRaw, expected, delta=2e-6)
          self.assertAlmostEqual(result.vEgo, expected, delta=.001)
          self.assertAlmostEqual(result.aEgo, 0., delta=.001)

  def test_other_honda_highway_speed_preserves_existing_calibration(self):
    CP = CarInterface.get_params(CAR.HONDA_CRV_5G, gen_empty_fingerprint(), [], False, False, False)
    state = CarState(CP)
    parsers = state.get_can_parsers(CP)
    state.update(parsers)
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    frames = [packer.make_can_msg('WHEEL_SPEEDS', CanBus(CP).pt, {f'WHEEL_SPEED_{s}': 108. for s in ('FL', 'FR', 'RL', 'RR')}),
              packer.make_can_msg('ENGINE_DATA', CanBus(CP).pt, {'XMISSION_SPEED': 110.})]
    parsers[Bus.pt].update([(1_000_000_000, frames)])
    result = state.update(parsers)
    self.assertAlmostEqual(CP.wheelSpeedFactor, 1.025)
    self.assertAlmostEqual(result.vEgoRaw, 30.)


class TestOdysseyEcoState(unittest.TestCase):
  def setUp(self):
    self.CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    self.CS = CarState(self.CP)
    self.parsers = self.CS.get_can_parsers(self.CP)
    self.CS.update(self.parsers)

  def test_factory_mode_requires_a_new_valid_powertrain_frame(self):
    self.assertFalse(self.CS.update(self.parsers).ecoModeValid)
    # Seven-byte frames with independent payloads and checksum in the final byte.
    for selected, payload in ((True, '0000800000a001'), (False, '0000000000a009')):
      data = bytes.fromhex(payload)
      self.parsers[Bus.pt].update([(1_000_000_000, [(0x221, data, 2)])])
      self.assertFalse(self.CS.update(self.parsers).ecoModeValid)
      self.parsers[Bus.pt].update([(1_000_000_000, [(0x221, data, 1)])])
      state = self.CS.update(self.parsers)
      self.assertTrue(state.ecoModeValid)
      self.assertEqual(state.ecoMode, selected)
      self.parsers[Bus.pt].update([(1_010_000_000, [])])
      self.assertFalse(self.CS.update(self.parsers).ecoModeValid)
      corrupt = data[:-1] + bytes([data[-1] ^ 1])
      self.parsers[Bus.pt].update([(1_020_000_000, [(0x221, corrupt, 1)])])
      state = self.CS.update(self.parsers)
      self.assertFalse(state.ecoModeValid)
      self.assertEqual(state.ecoMode, selected)

  def test_optional_econ_status_cannot_fault_can_health(self):
    parser = CANParser(DBC[self.CP.carFingerprint][Bus.pt], [('ECON_STATUS', float('nan'))], 1)
    for data in (b'', bytes.fromhex('0000800000a002'), bytes.fromhex('0000800000a001')):
      for frame in range(10):
        parser.update([(1_000_000_000 + frame * 40_000_000, [(0x221, data, 1)] if data else [])])
        self.assertTrue(parser.can_valid)
        self.assertFalse(parser.bus_timeout)
    parser.update([(10_000_000_000, [])])
    self.assertTrue(parser.can_valid)

  def test_odyssey_dbc_preserves_all_other_messages(self):
    original = CANPacker('acura_rdx_2020_can_generated').dbc
    odyssey = CANPacker(DBC[self.CP.carFingerprint][Bus.pt]).dbc
    self.assertEqual(original.addr_to_msg.keys(), odyssey.addr_to_msg.keys())
    for address, message in original.addr_to_msg.items():
      if address != 0x221:
        self.assertEqual(message, odyssey.addr_to_msg[address])
    self.assertEqual(DBC[CAR.ACURA_RDX_3G][Bus.pt], 'acura_rdx_2020_can_generated')


class TestOdysseySteering(unittest.TestCase):
  def test_steering_range_preserves_physical_seed_and_slew(self):
    for alpha_long in (False, True):
      CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], alpha_long, False, False)
      params = CarControllerParams(CP)
      self.assertEqual(params.STEER_MAX, 3840)
      self.assertEqual(params.STEER_DELTA_UP * params.STEER_MAX, 7680)
      self.assertEqual(params.STEER_DELTA_DOWN * params.STEER_MAX, 7680)
      self.assertAlmostEqual(CP.lateralTuning.torque.latAccelFactor, 1.05, places=6)
      self.assertAlmostEqual(CP.lateralTuning.torque.friction, .12, places=6)
      self.assertAlmostEqual(CP.maxLateralAccel, .9, places=6)
      self.assertAlmostEqual(CP.steerActuatorDelay, .15, places=6)
      torque_from_accel = CarInterface(CP).torque_from_lateral_accel()
      for demand, error, expected in ((.45, 0., .45 / 1.05 * 3840),
                                      (.45, .4, (.45 / 1.05 + .12) * 3840),
                                      (.45, -.4, (.45 / 1.05 - .12) * 3840),
                                      (-.45, 0., -.45 / 1.05 * 3840),
                                      (-.45, .4, (-.45 / 1.05 + .12) * 3840),
                                      (-.45, -.4, (-.45 / 1.05 - .12) * 3840)):
        with self.subTest(alpha_long=alpha_long, demand=demand, error=error):
          acceleration = demand + get_friction(error, .01, FRICTION_THRESHOLD, CP.lateralTuning.torque)
          self.assertAlmostEqual(torque_from_accel(acceleration, CP.lateralTuning.torque) * params.STEER_MAX,
                                 expected, delta=.01)

  def test_steering_wire_bounds_and_output_in_both_bus_modes(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    for alpha_long, econ, direction in product((False, True), (False, True), (-1, 1)):
      with self.subTest(alpha_long=alpha_long, econ=econ, direction=direction):
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], alpha_long, False, False)
        limit = 3840
        dbc = DBC[CP.carFingerprint][Bus.pt]
        controller = CarController({Bus.pt: dbc}, CP)
        bus = CanBus(CP).lkas
        parser = CANParser(dbc, [('STEERING_CONTROL', 0)], bus)
        safety = libsafety_py.libsafety
        config = CP.safetyConfigs[-1]
        self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
        safety.init_tests()
        safety.set_controls_allowed(True)
        control = structs.CarControl()
        control.enabled = control.latActive = True
        state = structs.CarState()
        state.canValid = state.ecoModeValid = True
        state.ecoMode = econ
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=math.nan, odyssey_engine_torque_ts_nanos=0,
                             odyssey_shift_activity=0, odyssey_target_gear=0, odyssey_target_gear_ts_nanos=0, odyssey_user_brake=0.,
                             odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
        counts = []
        for frame in range(300):
          state.vEgo = (22., 14.9, 33.1)[min(frame // 100, 2)]
          control.actuators.torque = direction * (.75 if frame < 100 else 1.5 if frame < 180 else -.5 if frame < 280 else .25)
          control.actuators.curvature = direction * 1.8 / state.vEgo**2
          control.currentCurvature = direction * 1.4 / state.vEgo**2
          control.latActive = frame != 280
          output, sends = controller.update(control.as_reader(), CS, frame * 10_000_000)
          steering = [(addr, dat, src) for addr, dat, src in sends if addr == 0xE4]
          self.assertEqual(len(steering), 1)
          self.assertEqual(steering[0][2], bus)
          for addr, dat, src in steering:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)))
            safety.set_controls_allowed(False)
            self.assertEqual(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)),
                             int.from_bytes(dat[:2], 'big', signed=True) == 0)
            safety.set_controls_allowed(True)
          parser.update([(frame * 10_000_000, steering)])
          value = parser.vl['STEERING_CONTROL']['STEER_TORQUE']
          self.assertEqual(parser.vl['STEERING_CONTROL']['STEER_TORQUE_REQUEST'], control.latActive)
          self.assertEqual(value, output.torqueOutputCan)
          self.assertAlmostEqual(output.torque, -value / limit, places=6)
          self.assertLessEqual(abs(value), limit)
          # Compare each ramp with elapsed-time slew, allowing only wire quantization.
          step = 7680 * DT_CTRL / limit
          if frame < 100:
            expected = min(step * (frame + 1), .75)
          elif frame < 180:
            expected = min(.75 + step * (frame - 99), 1.)
          elif frame < 280:
            expected = max(1. - step * (frame - 179), -.5)
          else:
            expected = min(step * (frame - 280), .25)
          self.assertLessEqual(abs(value + direction * expected * limit), 1.000001)
          if frame and frame not in (280, 281):
            self.assertLessEqual(abs(value - counts[-1]), 77)
          counts.append(value)
        self.assertEqual(counts[99], -direction * int(.75 * limit))
        self.assertEqual(counts[179], -direction * limit)
        self.assertEqual(counts[279], direction * int(.5 * limit))
        self.assertEqual(counts[280], 0)
        self.assertLessEqual(abs(counts[281]), 77)
        self.assertEqual(counts[-1], -direction * int(.25 * limit))


class TestOdysseyLongitudinal(unittest.TestCase):
  def test_factory_econ_switch_does_not_reuse_previous_powertrain_response(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    for initial, selected, can_valid, mode_valid in product((False, True), repeat=4):
      with self.subTest(initial=initial, selected=selected, can_valid=can_valid, mode_valid=mode_valid):
        controller = CarController({Bus.pt: DBC[CP.carFingerprint][Bus.pt]}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=20., canValid=True, ecoModeValid=True, ecoMode=initial)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .2
        controller.frame = 1
        controller.update(control.as_reader(), CS, 10_000_000)
        for frame in range(0, 102, 2):
          # Seed an offset without exhausting proportional headroom.
          controller.odyssey_gas_response.update(.2, -.2, 0., 20., 7, True, limits=(-600., 600.))
          controller.odyssey_coast_response.update(frame, 7, 0., -.3, True, True)
        controller.odyssey_gas_coast_release.update(0, -.1, .3, 20., -.03, 7, .2, True, True)
        self.assertGreater(controller.odyssey_gas_response.integral, 0.)
        self.assertTrue(controller.odyssey_coast_response.drag)
        self.assertTrue(controller.odyssey_gas_coast_release.active)
        controller.odyssey_brake_response_error.x = .3
        issued_correction = controller.odyssey_gas_response.correction
        CS.out.ecoMode, CS.out.canValid, CS.out.ecoModeValid = selected, can_valid, mode_valid
        controller.frame = 3  # Receive the mode change between 50 Hz longitudinal commands.
        controller.update(control.as_reader(), CS, 30_000_000)
        changed = initial != selected and can_valid and mode_valid
        self.assertEqual(controller.odyssey_eco_mode, selected if can_valid and mode_valid else initial)
        self.assertEqual(controller.odyssey_gas_response.integral == 0., changed)
        self.assertEqual(controller.odyssey_gas_response.correction, issued_correction)
        self.assertEqual(not controller.odyssey_gas_response.requests, changed)
        self.assertEqual(not controller.odyssey_coast_response.drag, changed)
        self.assertEqual(not controller.odyssey_gas_coast_release.active, changed)
        self.assertEqual(controller.odyssey_brake_response_error.x == 0., changed)

  def test_factory_econ_switch_preserves_gas_slew_while_restarting_feedback(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for initial in (False, True):
      with self.subTest(initial=initial):
        controller = CarController({Bus.pt: dbc}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=25., aEgo=1., canValid=True, ecoModeValid=True, ecoMode=initial)
        CS.odyssey_target_gear = 7
        CS.odyssey_car_gas = 1.
        CS.odyssey_user_brake = 0.
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .2
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

        def step(controller=controller, CS=CS, control=control, parser=parser):
          now = 1_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_target_gear_ts_nanos = CS.odyssey_engine_torque_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, sends)])
          return parser.vl['ACC_CONTROL']['GAS_COMMAND']

        for _ in range(100):
          step()
        previous_gas = parser.vl['ACC_CONTROL']['GAS_COMMAND']
        self.assertLess(controller.odyssey_gas_response.integral, -20.)
        CS.out.ecoMode = not initial
        gas = step()
        self.assertLessEqual(abs(gas - previous_gas), ODYSSEY_RESPONSE_SLEW_COUNTS + 1)
        feedforward = np.interp(control.actuators.accel, controller.params.BOSCH_GAS_LOOKUP_BP, controller.params.BOSCH_GAS_LOOKUP_V)
        instant_target = feedforward + ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * (control.actuators.accel - CS.out.aEgo)
        self.assertLess(abs(gas - instant_target), abs(previous_gas - instant_target))
        self.assertEqual(controller.odyssey_gas_response.integral, 0.)
        self.assertEqual(len(controller.odyssey_gas_response.requests), 1)
        self.assertFalse(controller.odyssey_gas_response.error.initialized)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], .2, delta=.01)

  def test_factory_econ_switch_does_not_relearn_issued_correction_at_zero_error(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for initial, prior_achieved in product((False, True), (0., .5, -1.25)):
      with self.subTest(initial=initial, prior_achieved=prior_achieved):
        controller = CarController({Bus.pt: dbc}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=25., aEgo=prior_achieved, canValid=True, ecoModeValid=True, ecoMode=initial)
        CS.odyssey_target_gear = 7
        CS.odyssey_car_gas = 1.
        CS.odyssey_user_brake = 0.
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .25
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

        def step(controller=controller, CS=CS, control=control, parser=parser):
          now = 1_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_target_gear_ts_nanos = CS.odyssey_engine_torque_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          if 0x1DF not in parser.update([(now, sends)]):
            return None
          accel = parser.vl['ACC_CONTROL']
          self.assertAlmostEqual(accel['ACCEL_COMMAND'], .25, places=6)
          self.assertFalse(accel['BRAKE_REQUEST'])
          return accel['GAS_COMMAND']

        feedforward = step()
        for _ in range(159):
          step()
        previous = parser.vl['ACC_CONTROL']['GAS_COMMAND']
        self.assertGreater(abs(previous - feedforward), ODYSSEY_RESPONSE_SLEW_COUNTS)
        settle_cycles = math.ceil(abs(previous - feedforward) / ODYSSEY_RESPONSE_SLEW_COUNTS) + 1

        CS.out.ecoMode = not initial
        CS.out.aEgo = control.actuators.accel
        for cycle in range(max(settle_cycles, ODYSSEY_RESPONSE_DELAY_FRAMES) + 5):
          if cycle == ODYSSEY_RESPONSE_DELAY_FRAMES + 1:
            CS.odyssey_target_gear = 8  # A gear change can restart an observer while output is still slewing.
          gas = step()
          step()  # Odd controller frame emits no ACC command.
          self.assertLessEqual(abs(gas - previous), ODYSSEY_RESPONSE_SLEW_COUNTS + 1)
          self.assertLessEqual(abs(gas - feedforward), abs(previous - feedforward))
          if cycle >= settle_cycles:
            self.assertEqual(gas, feedforward)
          previous = gas
        self.assertEqual(controller.odyssey_gas_response.integral, 0.)

  def test_added_gas_withdraws_when_settled_response_exceeds_request(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, gear_change in product((False, True), repeat=2):
      with self.subTest(econ=econ, gear_change=gear_change):
        controller = CarController({Bus.pt: dbc}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=25., aEgo=0., canValid=True, ecoModeValid=True, ecoMode=econ)
        CS.odyssey_target_gear, CS.odyssey_shift_activity = 7, 119
        CS.odyssey_car_gas, CS.odyssey_user_brake = 1., 0.
        CS.odyssey_computer_braking = False
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .05, 0.])
        control.actuators.accel = .8
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

        def step(controller=controller, CS=CS, control=control, parser=parser):
          now = 1_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, sends)])

        for _ in range(300):
          step()
        self.assertGreater(controller.odyssey_gas_response.correction, 300.)
        control.actuators.accel, CS.out.aEgo = .2, .6
        if gear_change:
          CS.odyssey_target_gear, CS.odyssey_shift_activity = 6, 102
        previous = controller.odyssey_gas_response.correction
        for _ in range(200):
          step()
          correction = controller.odyssey_gas_response.correction
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS + 1e-9)
          previous = correction
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], .2, delta=.01)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
        self.assertLessEqual(controller.odyssey_gas_response.correction, 0.)

  def test_gas_response_keeps_calibration_through_small_measurement_noise(self):
    request, noise = .4, .05
    for direction in (-1., 1.):
      with self.subTest(direction=direction):
        response = OdysseyGasResponse()
        for _ in range(300):
          response.update(request, request - direction * .2, 0., 25., 7, True, limits=(-500., 1500.))
        for _ in range(100):
          response.update(request, request, 0., 25., 7, True, limits=(-500., 1500.))
        offset = response.correction
        self.assertGreater(direction * offset, 100.)
        observed = []
        for frame in range(500):
          aego = request + noise * math.sin(2 * math.pi * frame / 50.)
          observed.append(response.update(request, aego, 0., 25., 7, True, limits=(-500., 1500.)))
        self.assertAlmostEqual(sum(observed[-200:]) / 200., offset, delta=ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * noise)

  def test_gas_entry_waits_for_received_brake_release(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for speed, dwell in product((5., 7.5, 20.), (2, 40)):
      for feedback in ('computer_braking', 'computer_braking_nan', 'user_brake'):
        with self.subTest(speed=speed, dwell=dwell, feedback=feedback):
          controller = CarController({Bus.pt: dbc}, CP)
          controller.odyssey_brake_selected = True
          CS = CarState(CP)
          CS.update(CS.get_can_parsers(CP))
          CS.out = structs.CarState(vEgo=speed, aEgo=-.3, canValid=True)
          CS.odyssey_target_gear = 7
          CS.odyssey_car_gas = 0.
          CS.odyssey_computer_braking = feedback.startswith('computer_braking')
          CS.odyssey_user_brake = .125 if feedback == 'user_brake' else math.nan if feedback == 'computer_braking_nan' else 0.
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
          control.actuators.accel = .05
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

          def step(controller=controller, CS=CS, control=control, parser=parser):
            now = 1_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
            output, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
            return output, parser.vl['ACC_CONTROL']

          for _ in range(dwell):
            output, signals = step()
            self.assertEqual(signals['BRAKE_REQUEST'], 0)
            self.assertEqual(signals['GAS_COMMAND'], -30000)
            self.assertEqual(output.gas, 0.)
            self.assertAlmostEqual(signals['ACCEL_COMMAND'], .05, delta=.01)
          control.actuators.accel = -.5
          for _ in range(2):
            _, signals = step()
          self.assertEqual(signals['BRAKE_REQUEST'], 1)
          self.assertEqual(signals['GAS_COMMAND'], -30000)
          control.actuators.accel = .05
          CS.odyssey_computer_braking = False
          CS.odyssey_user_brake = .015625
          for _ in range(2):
            output, signals = step()
          self.assertGreater(signals['GAS_COMMAND'], 0)
          self.assertEqual(signals['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(signals['ACCEL_COMMAND'], .05, delta=.01)

  def test_gas_entry_does_not_wait_without_reliable_active_braking(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for fault in ('idle', 'negative_feedback', 'nan_feedback', 'stale', 'future', 'missing',
                  'invalid_can', 'invalid_pose', 'low_speed', 'high_speed', 'already_gas'):
      with self.subTest(fault=fault):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_brake_selected = True
        controller.odyssey_gas_selected = fault == 'already_gas'
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        speed = 4.9 if fault == 'low_speed' else 35.1 if fault == 'high_speed' else 20.
        CS.out = structs.CarState(vEgo=speed, aEgo=-.3, canValid=fault != 'invalid_can')
        now = 1_000_000_000
        CS.odyssey_target_gear = 7
        CS.odyssey_car_gas = 0.
        CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = now - 5_000_000
        CS.odyssey_computer_braking_ts_nanos = {'stale': now - 60_000_000, 'future': now + 1,
                                               'missing': 0}.get(fault, now - 5_000_000)
        CS.odyssey_computer_braking = fault not in ('idle', 'negative_feedback', 'nan_feedback')
        CS.odyssey_user_brake = {'negative_feedback': -.125, 'nan_feedback': math.nan}.get(fault, 0.)
        control = structs.CarControl(enabled=True, longActive=True,
                                     orientationNED=[] if fault == 'invalid_pose' else [0., 0., 0.])
        control.actuators.accel = .05
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        _, sends = controller.update(control.as_reader(), CS, now)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        self.assertGreater(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], .05, delta=.01)

  def test_creep_braking_is_bounded_monotone_and_releases_with_request(self):
    for speed in (0.0, 0.5, 1.0, 1.5, 2.0, 5.0):
      requests = [-3.5 + i * 0.005 for i in range(741)]
      commands = [odyssey_creep_brake_accel(q, speed) for q in requests]
      self.assertTrue(all(left <= right + 1e-12 for left, right in zip(commands, commands[1:], strict=False)))
      for q, command in zip(requests, commands, strict=True):
        self.assertLessEqual(q - command, 0.25 + 1e-12)
        self.assertGreaterEqual(q - command, -1e-12)
        if q <= -0.8 or q >= 0.0 or speed >= 2.0:
          self.assertAlmostEqual(command, q)
    self.assertAlmostEqual(odyssey_creep_brake_accel(-0.3, 0.6), -0.55)
    self.assertAlmostEqual(odyssey_creep_brake_accel(-0.15, 0.6), -0.40)
    self.assertAlmostEqual(odyssey_creep_brake_accel(-0.1, 0.6), -0.35)
    self.assertAlmostEqual(odyssey_creep_brake_accel(-0.05, 0.6), -0.175)
    self.assertAlmostEqual(odyssey_creep_brake_accel(-0.3, 1.5), -0.425)
    for speed in (-1.0, math.nan, math.inf):
      self.assertEqual(odyssey_creep_brake_accel(-0.3, speed), -0.3)
    for request in (-0.8, -0.3, -0.1, 0.0):
      self.assertLess(abs(odyssey_creep_brake_accel(request - 1e-6, 0.5) -
                          odyssey_creep_brake_accel(request + 1e-6, 0.5)), 8e-6)

  def test_nonfinite_pitch_falls_back_to_raw_command_and_recovers(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request in (-0.6, 0.02, 0.6):
      for invalid_pitch in (math.nan, math.inf, -math.inf):
        with self.subTest(request=request, invalid_pitch=invalid_pitch):
          controller = CarController({Bus.pt: dbc}, CP)
          parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
          control = structs.CarControl()
          control.enabled = True
          control.longActive = True
          control.actuators.accel = request
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          state = structs.CarState()
          state.vEgo = 16.0
          CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=math.nan,
                               odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=3,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)

          def step(pitch, control=control, controller=controller, CS=CS, parser=parser):
            control.orientationNED = [0.0, pitch, 0.0]
            acc = []
            for _ in range(2):
              frame = controller.frame
              _, sends = controller.update(control.as_reader(), CS, frame * 10_000_000)
              acc.extend((addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1)
            self.assertEqual(len(acc), 1)
            parser.update([(frame * 10_000_000, acc)])
            return parser.vl['ACC_CONTROL']

          step(0.04)
          invalid = step(invalid_pitch)
          self.assertAlmostEqual(invalid['ACCEL_COMMAND'], request, delta=0.01)
          self.assertEqual(invalid['BRAKE_REQUEST'], request < 0.0)
          if request > 0.0:
            raw_gas = float((request - controller.params.BOSCH_GAS_LOOKUP_BP[0]) /
                            (controller.params.BOSCH_GAS_LOOKUP_BP[-1] - controller.params.BOSCH_GAS_LOOKUP_BP[0]) *
                            controller.params.BOSCH_GAS_LOOKUP_V[-1])
            self.assertAlmostEqual(invalid['GAS_COMMAND'], raw_gas, delta=1)
          restored = step(0.04)
          self.assertTrue(math.isfinite(controller.odyssey_pitch.x))
          self.assertTrue(math.isfinite(restored['ACCEL_COMMAND']))

  def test_received_engine_torque_is_parsed_from_odyssey_powertrain_bus(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    parser = CarState(CP).get_can_parsers(CP)[Bus.pt]
    dbc = DBC[CP.carFingerprint][Bus.pt]
    packer = CANPacker(dbc)
    now_nanos = 1_000_000_000
    parser.update([(now_nanos, [packer.make_can_msg('GAS_PEDAL_2', parser.bus,
                                                     {'ENGINE_TORQUE_ESTIMATE': -145, 'CAR_GAS': 0})])])
    self.assertEqual(parser.vl['GAS_PEDAL_2']['ENGINE_TORQUE_ESTIMATE'], -145)
    self.assertEqual(parser.vl['GAS_PEDAL_2']['CAR_GAS'], 0)
    self.assertEqual(parser.ts_nanos['GAS_PEDAL_2']['ENGINE_TORQUE_ESTIMATE'], now_nanos)

  def test_larger_positive_request_does_not_reduce_gas_in_the_same_vehicle_state(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for eco in (False, True):
      with self.subTest(eco=eco):
        commands = []
        for request in (.50, .52, .54, .56, .58, .60, .62, .64, .66, .68, .70, .72, .74, .76, .78, .80, .90, 1.0):
          controller = CarController({Bus.pt: dbc}, CP)
          controller.odyssey_pitch.x = .04
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .04, 0.])
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          state = structs.CarState(vEgo=14., aEgo=1., canValid=True, ecoMode=eco, ecoModeValid=True)
          CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=0., odyssey_target_gear=7, odyssey_shift_activity=119,
                               odyssey_user_brake=0., odyssey_computer_braking=False)
          parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
          for frame in range(65):
            control.actuators.accel = request if frame == 64 else .65
            now = 1_000_000_000 + frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
            _, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, sends)])
          signals = parser.vl['ACC_CONTROL']
          self.assertEqual(signals['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(signals['ACCEL_COMMAND'], request, delta=.01)
          commands.append(signals['GAS_COMMAND'])
        self.assertEqual(commands, sorted(commands))

  def test_grade_gas_load_is_continuous_through_negative_transition(self):
    pitch = 0.03
    grade_accel = math.sin(pitch) * ACCELERATION_DUE_TO_GRAVITY * ODYSSEY_GRADE_GAIN
    self.assertEqual(ODYSSEY_GRADE_GAIN, 0.8)
    self.assertAlmostEqual(odyssey_grade_gas_accel(0.0, pitch), grade_accel)
    self.assertGreater(odyssey_grade_gas_accel(-0.10, pitch), -0.10)
    self.assertAlmostEqual(odyssey_grade_gas_accel(-0.20, pitch), -0.20 + grade_accel)
    for request in (ODYSSEY_ROAD_BRAKE_ENTRY, -0.20, 0.0):
      self.assertAlmostEqual(odyssey_grade_gas_accel(request - 1e-6, pitch),
                             odyssey_grade_gas_accel(request + 1e-6, pitch), delta=1e-4)
    # Grade load preserves net-request sensitivity across active deceleration and climbs.
    for request in (-0.30, -0.20, -0.10, 0.0, 0.30, 1.2):
      self.assertAlmostEqual(odyssey_grade_gas_accel(request, pitch) - odyssey_grade_gas_accel(request - 0.01, pitch), 0.01)
      self.assertAlmostEqual(odyssey_grade_gas_accel(request, pitch) - request, grade_accel)
    self.assertEqual(odyssey_grade_gas_accel(0.3, 0.0), 0.3)
    self.assertAlmostEqual(odyssey_grade_gas_accel(0.3, -pitch), 0.3 - grade_accel)
    self.assertAlmostEqual(odyssey_grade_gas_accel(1.2, -pitch), 1.2 - grade_accel)

  def test_downhill_gas_load_remains_present_through_zero_request(self):
    for pitch in (-0.01, -0.03, -0.08):
      with self.subTest(pitch=pitch):
        zero = odyssey_grade_gas_accel(0.0, pitch)
        self.assertLess(zero, -0.05)
        self.assertGreaterEqual(zero, CarControllerParams.BOSCH_GAS_LOOKUP_BP[0])
        requests = [-0.3 + i * 0.001 for i in range(901)]
        mapped = [odyssey_grade_gas_accel(q, pitch) for q in requests]
        self.assertTrue(all(left <= right for left, right in zip(mapped, mapped[1:], strict=False)))
        for request in (0.0, 0.3, CarControllerParams.BOSCH_GAS_LOOKUP_BP[0] - math.sin(pitch) * ACCELERATION_DUE_TO_GRAVITY * ODYSSEY_GRADE_GAIN):
          self.assertAlmostEqual(odyssey_grade_gas_accel(request - 1e-6, pitch),
                                 odyssey_grade_gas_accel(request + 1e-6, pitch), delta=3e-6)

  def test_small_downhill_requests_preserve_wire_accel_and_stable_domains(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request in (-0.05, 0.0, 0.02, 0.15):
      gas = []
      for pitch in (0.0, -0.03, -0.08):
        with self.subTest(request=request, pitch=pitch):
          safety = libsafety_py.libsafety
          config = CP.safetyConfigs[-1]
          self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
          safety.init_tests()
          safety.set_controls_allowed(True)
          controller = CarController({Bus.pt: dbc}, CP)
          controller.odyssey_pitch.x = pitch
          controller.odyssey_gas_selected = True
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., pitch, 0.])
          control.actuators.accel = request
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          state = structs.CarState(vEgo=22., aEgo=request, canValid=True)
          CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=0., odyssey_shift_activity=119, odyssey_target_gear=7,
                               odyssey_user_brake=0., odyssey_computer_braking=False)
          parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
          for frame in range(100):
            now = 1_000_000_000 + frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
            output, sends = controller.update(control.as_reader(), CS, now)
            messages = [msg for msg in sends if msg[0] == 0x1DF]
            if not messages:
              continue
            for addr, dat, bus in messages:
              self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
            parser.update([(now, messages)])
            signals = parser.vl['ACC_CONTROL']
            self.assertAlmostEqual(signals['ACCEL_COMMAND'], request, delta=.01)
            self.assertAlmostEqual(output.accel, request, delta=.01)
            self.assertEqual(signals['BRAKE_REQUEST'], 0)
            if request > 0.0:
              self.assertGreaterEqual(signals['GAS_COMMAND'], 0)
            if request < 0.0 and pitch < 0.0:
              self.assertEqual(signals['GAS_COMMAND'], -30000)
          gas.append(parser.vl['ACC_CONTROL']['GAS_COMMAND'])
      self.assertLess(gas[1], gas[0] - 100)
      self.assertLessEqual(gas[2], gas[1])

  def test_negative_request_uphill_gas_scales_with_grade_without_reversing_request_order(self):
    mild = odyssey_grade_gas_accel(-0.20, 0.02)
    steep = odyssey_grade_gas_accel(-0.20, 0.07)
    self.assertGreater(mild, -0.20)
    self.assertGreater(steep, mild)
    self.assertGreater(odyssey_grade_gas_accel(-0.10, 0.07), 0.0)
    for pitch in (0.001, 0.02, 0.07, 0.20):
      requests = [ODYSSEY_ROAD_BRAKE_ENTRY + i * 0.001 for i in range(501)]
      mapped = [odyssey_grade_gas_accel(request, pitch) for request in requests]
      self.assertTrue(all(left <= right + 1e-10 for left, right in zip(mapped, mapped[1:], strict=False)))
      self.assertAlmostEqual(odyssey_grade_gas_accel(-0.20 - 1e-6, pitch),
                             odyssey_grade_gas_accel(-0.20 + 1e-6, pitch), delta=5e-6)
      self.assertAlmostEqual(odyssey_grade_gas_accel(-1e-6, pitch),
                             odyssey_grade_gas_accel(0.0, pitch), delta=5e-6)
      self.assertAlmostEqual(odyssey_grade_gas_accel(0.0, pitch),
                             odyssey_grade_gas_accel(1e-6, pitch), delta=5e-6)
    self.assertAlmostEqual(odyssey_grade_gas_accel(-0.10, 0.08) - odyssey_grade_gas_accel(-0.20, 0.08), 0.10)

  def test_uphill_load_is_consistent_across_zero_and_positive_requests(self):
    for pitch, request in product((.04, .07, .09), (-.2, -.1, 0., .05, .2, .3, 1.)):
      with self.subTest(pitch=pitch, request=request):
        load = ACCELERATION_DUE_TO_GRAVITY * math.sin(pitch) * ODYSSEY_GRADE_GAIN
        self.assertAlmostEqual(odyssey_grade_gas_accel(request, pitch) - request, load)

  def test_gas_response_waits_for_vehicle_delay_before_adding_gas(self):
    response = OdysseyGasResponse()

    def update(request=0.0, aego=-0.3, pitch=0.06, gear=1, eligible=True):
      return response.update(request, aego, pitch, 20.0, gear, eligible)

    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES):
      self.assertEqual(update(), 0.0)
    self.assertGreater(update(), 0.0)
    for _ in range(100):
      update()
    self.assertGreater(response.correction, 0.0)
    self.assertLessEqual(response.correction, ODYSSEY_RESPONSE_MAX_COUNTS)

    # A stronger deceleration request must unwind the old positive correction.
    previous = response.correction
    self.assertLess(update(request=-0.2), previous)
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES * 2):
      update(request=-0.2, aego=0.2)
    self.assertLess(response.correction, 0.0)
    self.assertEqual(update(eligible=False), 0.0)
    self.assertEqual(response.correction, 0.0)
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES):
      self.assertEqual(update(gear=2), 0.0)
    self.assertGreater(update(gear=2), 0.0)

  def test_launch_gas_response_waits_for_fresh_released_brakes(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, aego, feedback in product((False, True), (0., 1.), ('computer', 'pressure', 'stale', 'missing')):
      with self.subTest(econ=econ, aego=aego, feedback=feedback):
        controller = CarController({Bus.pt: dbc}, CP)
        state = structs.CarState(vEgo=0., aEgo=aego, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False,
                             acc_hud={}, lkas_hud={}, stock_brake={}, odyssey_car_gas=0.,
                             odyssey_engine_torque_ts_nanos=0, odyssey_target_gear=1, odyssey_shift_activity=30,
                             odyssey_target_gear_ts_nanos=0, odyssey_user_brake=0.,
                             odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .3
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(132):
          now = 1_000_000_000 + frame * 10_000_000
          holding = frame < 80
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = now
          CS.odyssey_computer_braking_ts_nanos = (0 if feedback == 'missing' else now - 100_000_000) if holding else now
          if feedback in ('computer', 'pressure'):
            CS.odyssey_computer_braking_ts_nanos = now
          CS.odyssey_computer_braking = holding and feedback == 'computer'
          CS.odyssey_user_brake = .03125 if holding and feedback == 'pressure' else 0.
          if not holding:
            state.aEgo = 0.
          output, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, sends)])
          wire = parser.vl['ACC_CONTROL']
          self.assertAlmostEqual(wire['ACCEL_COMMAND'], .3, delta=.005)
          self.assertEqual(wire['BRAKE_REQUEST'], 0)
          self.assertEqual(wire['STANDSTILL'], 0)
          self.assertEqual(wire['STANDSTILL_RELEASE'], 1)
          self.assertGreater(wire['GAS_COMMAND'], 0.)
          response = controller.odyssey_gas_response
          if holding:
            self.assertFalse(response.requests)
            self.assertEqual(response.integral, 0.)
            self.assertEqual(response.correction, 0.)
            self.assertAlmostEqual(output.gas, 1600. * (.3 + .2) / 2.2, delta=1.)
          elif frame < 130:
            self.assertEqual(response.correction, 0.)
        self.assertGreater(response.correction, 0.)

  def test_gas_response_reduces_startup_overacceleration_without_adding_gas(self):
    response = OdysseyGasResponse()
    for _ in range(15):
      self.assertEqual(response.update(0.02, -0.15, -0.03, 30.0, 1, True), 0.0)
    for _ in range(5):
      previous = response.correction
      correction = response.update(-0.02, 0.15, -0.03, 30.0, 1, True)
      self.assertLess(correction, 0.0)
      self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
      self.assertLessEqual(abs(correction), ODYSSEY_RESPONSE_MAX_COUNTS)
    previous = response.correction
    self.assertLess(response.update(0.04, 1.0, -0.03, 30.0, 1, True), previous)
    previous = response.correction
    self.assertGreater(response.update(0.04, 0.0, -0.03, 30.0, 1, True), previous)
    self.assertEqual(response.update(-0.02, 0.15, -0.03, 30.0, 1, False), 0.0)
    self.assertFalse(response.requests)
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES - 1):
      previous = response.correction
      correction = response.update(0.02, 1.0, -0.03, 30.0, 1, True)
      self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
      self.assertLessEqual(abs(correction), ODYSSEY_RESPONSE_MAX_COUNTS)
    self.assertEqual(correction, -ODYSSEY_RESPONSE_MAX_COUNTS)

  def test_gas_response_corrects_excess_while_startup_request_rises(self):
    response = OdysseyGasResponse()
    self.assertEqual(response.update(.1, .1, .02, 20.0, 7, True), 0.0)
    self.assertLess(response.update(.11, .4, .02, 20.0, 7, True), 0.0)

  def test_gas_response_can_remove_available_gas_during_startup(self):
    for available in (60., 600.):
      with self.subTest(available=available):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES):
          previous = response.correction
          correction = response.update(.2, 1.2, 0., 20., 6, True, limits=(-available, 700.))
          self.assertGreaterEqual(correction, -available)
          self.assertLessEqual(correction, 0.)
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertEqual(response.integral, 0.)
        if available > ODYSSEY_RESPONSE_MAX_COUNTS:
          self.assertLess(correction, -ODYSSEY_RESPONSE_MAX_COUNTS)
        else:
          self.assertEqual(correction, -available)
        for _ in range(100):
          previous = response.correction
          correction = response.update(.2, 1.2, 0., 20., 6, True, limits=(-available, 700.))
          self.assertGreaterEqual(correction, -available)
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertGreaterEqual(response.integral, -available)
          self.assertLessEqual(response.integral, ODYSSEY_RESPONSE_MAX_COUNTS)
        issued = correction
        for _ in range(math.ceil(available / ODYSSEY_RESPONSE_SLEW_COUNTS) + ODYSSEY_RESPONSE_DELAY_FRAMES):
          previous = response.correction
          correction = response.update(.2, .2, 0., 20., 7, True, limits=(-available, 700.))
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertLessEqual(correction, 0.)
        self.assertEqual(correction, issued)
        for _ in range(100):
          correction = response.update(.2, -.8, 0., 20., 7, True, limits=(-available, 700.))
          self.assertLessEqual(correction, 700.)
          self.assertLessEqual(response.integral, 700.)

  def test_gas_feedback_reaches_zero_without_changing_acceleration(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    controller.odyssey_pitch.x = -.03
    state = structs.CarState(vEgo=20., aEgo=.9, canValid=True)
    CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=.1, odyssey_engine_torque_ts_nanos=0, odyssey_target_gear=7,
                         odyssey_shift_activity=119, odyssey_target_gear_ts_nanos=0,
                         odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
    control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -.03, 0.])
    control.actuators.accel = .2
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    for frame in range(120):
      now = 1_000_000_000 + frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
      previous = controller.odyssey_gas_response.correction
      output, sends = controller.update(control.as_reader(), CS, now)
      parser.update([(now, sends)])
      self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], .2, delta=.005)
      self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
      self.assertAlmostEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], output.gas, delta=1.)
      self.assertGreaterEqual(output.gas, 0.)
      response = controller.odyssey_gas_response
      self.assertLessEqual(abs(response.correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
      self.assertLessEqual(abs(response.integral), ODYSSEY_RESPONSE_MAX_COUNTS)
    self.assertLess(response.correction, -ODYSSEY_RESPONSE_MAX_COUNTS)
    self.assertEqual(output.gas, 0.)

  def test_gas_response_uses_latest_tracking_error_with_delayed_feedback(self):
    for request, aego, direction in ((.7, .9, -1), (.3, .1, 1)):
      with self.subTest(request=request):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 1):
          self.assertEqual(response.update(.5, .5, .02, 20.0, 7, True), 0.0)
        self.assertGreater(direction * response.update(request, aego, .02, 20.0, 7, True), 0.0)

    for request, aego in ((.55, .525), (.45, .475)):
      with self.subTest(request=request):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 1):
          response.update(.5, .5, .02, 20.0, 7, True)
        self.assertEqual(response.update(request, aego, .02, 20.0, 7, True), 0.0)

    for aego, request in ((.2, .21), (.8, .79)):
      with self.subTest(aego=aego):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 30):
          response.update(.5, aego, .02, 20.0, 7, True)
        retained = response.integral
        for _ in range(15):
          previous = response.correction
          correction = response.update(request, aego, .02, 20.0, 7, True)
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
        # A smaller current error limits the proportional term, while the offset remains bounded.
        self.assertLessEqual(abs(response.integral - retained), ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * abs(request - aego) * .3 + 1e-6)
        self.assertAlmostEqual(correction - response.integral, ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * (request - aego))

  def test_gas_response_retains_correction_at_requested_acceleration(self):
    for direction in (-1, 1):
      with self.subTest(direction=direction):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 100):
          response.update(.2, .2 - direction * .03, 0., 20., 6, True)
        previous = response.correction
        for _ in range(50):
          correction = response.update(.2, .2, 0., 20., 6, True)
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          previous = correction
        self.assertGreater(direction * correction, 10.)
        self.assertLess(abs(correction), ODYSSEY_RESPONSE_MAX_COUNTS)

  def test_gas_response_converges_after_request_change_with_available_headroom(self):
    # Illustrative delayed plant: a convergence regression, not an identified Honda gas gain.
    for initial_request, gain, bias in product((.2, .8), (.001, .003), (-.3, -.06, .06, .3)):
      with self.subTest(initial_request=initial_request, gain=gain, bias=bias):
        response = OdysseyGasResponse()
        delay = deque([initial_request + bias] * 36)
        achieved = initial_request + bias
        previous_command = initial_request
        errors = []
        for frame in range(2000):
          request = initial_request if frame < 1000 else .1
          correction = response.update(request, achieved, 0., 20., 6, True, limits=(-600., 600.))
          command = request + gain * correction
          if frame == 1000:
            self.assertLess(command, previous_command)
          previous_command = command
          delay.append(command + bias)
          achieved += (delay.popleft() - achieved) * DT_CTRL * 2 / (.15 + DT_CTRL * 2)
          if frame >= 1900:
            errors.append(abs(request - achieved))
        self.assertLess(sum(errors) / len(errors), .003)

  def test_gas_response_retained_reduction_follows_available_headroom(self):
    response = OdysseyGasResponse()
    for _ in range(300):
      response.update(.2, .4, 0., 20., 6, True, limits=(-600., 100.))
    self.assertLess(response.integral, -ODYSSEY_RESPONSE_MAX_COUNTS)
    for _ in range(30):
      previous = response.correction
      correction = response.update(.2, .2, 0., 20., 6, True, limits=(-50., 100.))
      self.assertGreaterEqual(response.integral, -50.)
      self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
    self.assertEqual(correction, -50.)
    self.assertEqual(response.update(.2, .2, 0., 20., 6, False), 0.)
    self.assertEqual(response.integral, 0.)

  def test_gas_response_withdraws_added_gas_at_the_floor_before_delayed_error(self):
    for mapped_gas, achieved, withdraw in ((0., -.1, True), (0., -.5, False), (30., -.1, False)):
      with self.subTest(mapped_gas=mapped_gas, achieved=achieved):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES * 2):
          response.update(.1, 0., .04, 20., 7, True, limits=(-100., 100.))
        learned = response.integral
        self.assertGreater(learned, 0.)
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES // 2):
          previous = response.correction
          response.update(-.6, achieved, .04, 20., 7, True, limits=(-mapped_gas, 100.))
          self.assertLessEqual(abs(response.correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
        self.assertEqual(response.integral, learned)
        if withdraw:
          self.assertEqual(response.correction, 0.)
        else:
          self.assertGreater(response.correction, 0.)

  def test_gas_response_saturation_unwinds_without_storing_excess(self):
    for direction in (-1, 1):
      with self.subTest(direction=direction):
        response = OdysseyGasResponse()
        for _ in range(300):
          response.update(.2, .2 - direction * 2., 0., 20., 6, True)
        self.assertEqual(response.correction, direction * ODYSSEY_RESPONSE_MAX_COUNTS)
        self.assertEqual(response.integral, 0.)
        for _ in range(100):
          previous = response.correction
          response.update(.2, .2 + direction * .3, 0., 20., 6, True)
          self.assertLessEqual(abs(response.correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertLessEqual(abs(response.correction), ODYSSEY_RESPONSE_MAX_COUNTS)
        self.assertLess(direction * response.correction, 0.)

  def test_gas_response_does_not_store_unavailable_correction(self):
    for direction, limits in ((-1, (-5., 100.)), (1, (-100., 5.))):
      with self.subTest(direction=direction):
        response = OdysseyGasResponse()
        for _ in range(300):
          response.update(.2, .2 - direction * .03, 0., 20., 6, True, limits=limits)
        self.assertEqual(response.correction, direction * 5.)
        self.assertEqual(response.integral, 0.)
        self.assertEqual(response.update(.2, .2, 0., 20., 6, True, limits=limits), 0.)
        for _ in range(50):
          response.update(.2, .2 - direction * .05, 0., 20., 6, True)
        self.assertGreater(direction * response.integral, 5.)
        for _ in range(250):
          response.update(.2, .2 + direction * .01, 0., 20., 6, True, limits=limits)
        self.assertLess(direction * response.integral, 5.)
        self.assertLess(direction * response.correction, 0.)
        invalid_limits = (math.nan, 100.) if direction < 0 else (-100., math.nan)
        self.assertEqual(response.update(.2, .2, 0., 20., 6, True, limits=invalid_limits), 0.)
        self.assertEqual(response.integral, 0.)

  def test_gas_response_preserves_issued_correction_with_available_headroom(self):
    for upper in (150., 600.):
      with self.subTest(upper=upper):
        response = OdysseyGasResponse()
        for _ in range(300):
          previous = response.correction
          correction = response.update(.2, -.5, .04, 20., 6, True, limits=(-600., upper))
          self.assertLessEqual(correction, upper)
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertLessEqual(response.integral, upper)
        self.assertGreater(correction, ODYSSEY_RESPONSE_MAX_COUNTS)
        issued = correction
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES):
          correction = response.update(.2, -.5, .04, 20., 7, True, limits=(-600., upper))
          self.assertEqual(correction, issued)
          self.assertLessEqual(response.integral, upper)
        for _ in range(100):
          previous = response.correction
          correction = response.update(.2, .2, .04, 20., 7, True, limits=(-600., upper))
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
        self.assertEqual(correction, issued)

  def test_gas_response_warmup_reduction_respects_headroom(self):
    for lower, achieved in product((-5., -50.), (0., .2, .4)):
      with self.subTest(lower=lower, achieved=achieved):
        response = OdysseyGasResponse()
        for _ in range(300):
          response.update(.2, .4, 0., 20., 6, True, limits=(-600., 600.))
        self.assertLess(response.correction, -50.)
        issued = response.correction
        response.clear_observer()
        correction = response.update(.2, achieved, 0., 20., 6, True, limits=(lower, 600.))
        self.assertLessEqual(abs(correction - issued), ODYSSEY_RESPONSE_SLEW_COUNTS)
        self.assertLessEqual(correction, 0.)
        self.assertGreaterEqual(response.integral, lower)
        self.assertLessEqual(response.integral, 0.)
        if achieved == .2:
          self.assertLess(response.integral, 0.)
        self.assertFalse(response.error.initialized)
        self.assertEqual(len(response.requests), 1)

  def test_shift_sample_does_not_erase_gas_reduction(self):
    for change in ('gear', 'activity', 'clear'):
      with self.subTest(change=change):
        response = OdysseyGasResponse()
        for _ in range(300):
          response.update(.2, .4, 0., 20., 6, True, shift_activity=102, limits=(-600., 600.))
        issued = response.correction
        self.assertLess(issued, -50.)
        if change == 'clear':
          response.clear_observer()
        gear = 7 if change == 'gear' else 6
        activity = 110 if change == 'activity' else 102
        retained = issued + .02 * ODYSSEY_RESPONSE_COUNTS_PER_ACCEL
        for frame in range(ODYSSEY_RESPONSE_DELAY_FRAMES):
          achieved = .18 if frame == 0 else .1 if frame == 1 else .2
          if frame == 1:
            retained += ODYSSEY_RESPONSE_SLEW_COUNTS
          correction = response.update(.2, achieved, 0., 20., gear, True,
                                       shift_activity=activity, limits=(-600., 600.))
          self.assertAlmostEqual(correction, retained)
          self.assertFalse(response.error.initialized)
        # Fresh sustained under-response still restores gas after the observer is ready.
        for _ in range(100):
          previous = response.correction
          correction = response.update(.2, .1, 0., 20., gear, True,
                                       shift_activity=activity, limits=(-600., 600.))
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
        self.assertGreater(correction, retained)

  def test_gas_response_reverse_error_respects_integral_headroom(self):
    for lower in (-5., -50., -600.):
      with self.subTest(lower=lower):
        response = OdysseyGasResponse()
        response.correction = 20.
        response.update(.2, .7, 0., 20., 6, True, limits=(lower, 600.))
        self.assertGreaterEqual(response.integral, lower)
        self.assertLessEqual(response.integral, 20.)
        self.assertLessEqual(abs(response.correction - 20.), ODYSSEY_RESPONSE_SLEW_COUNTS)

  def test_small_excess_does_not_erase_issued_gas_after_observer_restart(self):
    for change, excess in product(('gear', 'activity', 'clear'), (1e-6, .001, .02)):
      with self.subTest(change=change, excess=excess):
        response = OdysseyGasResponse()
        for _ in range(100):
          response.update(.2, .17, .04, 20., 6, True,
                          shift_activity=102, limits=(-600., 600.))
        issued = response.correction
        self.assertGreater(issued, 10.)
        if change == 'clear':
          response.clear_observer()
        correction = response.update(.2, .2 + excess, .04, 20., 7 if change == 'gear' else 6, True,
                                     shift_activity=110 if change == 'activity' else 102,
                                     limits=(-600., 600.))
        self.assertLess(correction, issued)
        self.assertLessEqual(issued - correction, ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * excess + 1e-8)

  def test_gas_feedback_preserves_headroom_after_a_request_change(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request, achieved, next_request, pitch in ((-.19, .11, -.17, 0.), (2., 1.7, 1.8, 0.),
                                                  (1.95, 1.35, 1.8, 0.), (.6, .9, .8, -.115)):
      with self.subTest(request=request):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_pitch.x = pitch
        state = structs.CarState(vEgo=20., canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=.1, odyssey_engine_torque_ts_nanos=0, odyssey_target_gear=7,
                             odyssey_shift_activity=0, odyssey_target_gear_ts_nanos=0,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., pitch, 0.])
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(320):
          control.actuators.accel = .2 if frame < 2 else request if frame < 300 else next_request
          state.aEgo = .2 if frame < 2 else achieved if frame < 300 else next_request
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          output, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, sends)])
          signals = parser.vl['ACC_CONTROL']
          self.assertEqual(signals['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(signals['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
          self.assertAlmostEqual(signals['GAS_COMMAND'], output.gas, delta=1.)
          if frame == 298:
            if achieved < request:
              gas_req = odyssey_grade_gas_accel(request, controller.odyssey_pitch.x)
              req_mapped = float(np.interp(gas_req, controller.params.BOSCH_GAS_LOOKUP_BP, controller.params.BOSCH_GAS_LOOKUP_V))
              self.assertGreater(output.gas, req_mapped)
              self.assertLessEqual(output.gas, controller.params.BOSCH_GAS_MAX)
            else:
              self.assertAlmostEqual(output.gas, 0., delta=1e-4)
        gas_request = odyssey_grade_gas_accel(next_request, controller.odyssey_pitch.x)
        mapped = float(np.interp(gas_request, controller.params.BOSCH_GAS_LOOKUP_BP, controller.params.BOSCH_GAS_LOOKUP_V))
        if achieved < request:
          self.assertGreater(controller.odyssey_gas_response.integral, 0.)
          self.assertLessEqual(output.gas, controller.params.BOSCH_GAS_MAX)
        else:
          self.assertEqual(controller.odyssey_gas_response.integral, 0.)
          self.assertAlmostEqual(output.gas, mapped, delta=1e-4)

  def test_gas_response_drops_retained_offset_when_feedback_is_invalid(self):
    for change in ('inactive', 'invalid'):
      with self.subTest(change=change):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 100):
          response.update(.2, 0., .04, 20., 6, True, shift_activity=102)
        self.assertGreater(response.integral, 0.)
        for _ in range(10):
          response.update(.2, .2, math.nan if change == 'invalid' else .04, 20., 6, change != 'inactive',
                          shift_activity=102)
        self.assertEqual(response.integral, 0.)

  def test_gas_response_does_not_reintroduce_error_after_observer_warmup(self):
    # Keep the illustrative plant unchanged to isolate the observer's state transition.
    for gain, bias, change in product((.001, .003), (-.3, -.15, -.06, .06, .15, .3), ('gear', 'activity', 'grade', 'clear')):
      with self.subTest(gain=gain, bias=bias, change=change):
        response = OdysseyGasResponse()
        achieved = .2 - bias
        delay = deque([achieved] * 25)
        errors = []
        for frame in range(2200):
          changed = frame >= 2000
          if frame == 2000 and change == 'clear':
            response.clear_observer()
          correction = response.update(.2, achieved, .02 if changed and change == 'grade' else .04,
                                       20., 7 if changed and change == 'gear' else 6, True,
                                       shift_activity=110 if changed and change == 'activity' else 102,
                                       limits=(-600., 600.))
          delay.append(.2 - bias + gain * correction)
          achieved += (delay.popleft() - achieved) * .02 / (.15 + .02)
          if changed:
            errors.append(abs(.2 - achieved))
        self.assertLess(max(errors), .003)

  def test_gas_response_preserves_issued_correction_through_observer_warmup(self):
    for change in ('gear', 'activity', 'grade'):
      with self.subTest(change=change):
        response = OdysseyGasResponse()
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 50):
          response.update(.2, .1, .04, 20., 6, True, shift_activity=102)
        issued = response.correction
        self.assertGreater(issued, 20.)
        self.assertLess(issued, ODYSSEY_RESPONSE_MAX_COUNTS)
        gear = 7 if change == 'gear' else 6
        activity = 110 if change == 'activity' else 102
        pitch = .02 if change == 'grade' else .04
        for _ in range(4):
          correction = response.update(.2, .1, pitch, 20., gear, True, shift_activity=activity)
          self.assertEqual(correction, issued)
          self.assertEqual(response.integral, correction)
        self.assertLess(response.update(.2, .1, pitch, 20., gear, True, shift_activity=activity, limits=(-100., 0.)), issued)
        self.assertEqual(response.integral, 0.)
        # Holding an issued correction cannot add gas or exceed current headroom.
        for _ in range(5):
          previous = response.correction
          correction = response.update(.2, .2, pitch, 20., gear, True, shift_activity=activity, limits=(-100., 15.))
          self.assertLessEqual(correction, previous)
          self.assertLessEqual(previous - correction, ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertLessEqual(response.integral, 15.)
        self.assertEqual(correction, 15.)
        # Current excess response still removes gas before the new observer is ready.
        for _ in range(5):
          previous = response.correction
          correction = response.update(.2, .4, pitch, 20., gear, True, shift_activity=activity)
          self.assertLessEqual(correction, previous)
          self.assertLessEqual(previous - correction, ODYSSEY_RESPONSE_SLEW_COUNTS)
        self.assertLess(correction, 0.)
        self.assertLess(len(response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES)
        self.assertEqual(response.integral, 0.)
        self.assertEqual(response.update(.2, .1, pitch, 20., gear, False, shift_activity=activity), 0.)
        self.assertFalse(response.requests)

  def test_coast_handoff_does_not_reintroduce_a_learned_gas_excess(self):
    faults = (None, 'reverse_error', 'positive_offset', 'can', 'gas_pedal', 'brake_pedal', 'brake_feedback',
              'pressure', 'invalid_pressure', 'invalid_response', 'gear', 'activity', 'mode', 'pose', 'inactive',
              'stopping', 'gear_age', 'brake_age', 'brake_command', 'large_offset', 'resume_gear', 'resume_activity',
              'resume_mode')
    for econ, fault in product((False, True), faults):
      with self.subTest(econ=econ, fault=fault):
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
        dbc = DBC[CP.carFingerprint][Bus.pt]
        controller = CarController({Bus.pt: dbc}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=20., aEgo=-.1, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS.odyssey_target_gear, CS.odyssey_shift_activity = 7, 119
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        controller.frame = 1
        controller.update(control.as_reader(), CS, 1_010_000_000)
        response = controller.odyssey_gas_response
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 50):
          response.update(.1, -.1 if fault == 'positive_offset' else .3, 0., 20., 7, True,
                          shift_activity=119, limits=(-300., 1700.))
        offset = response.integral
        if fault == 'large_offset':
          response.integral = offset = -800.
          response.correction = -850.
        self.assertNotEqual(response.correction, offset)  # Coast must retain the offset, not the transient proportional term.
        controller.odyssey_gas_selected = True
        controller.gas = 200.
        if fault == 'positive_offset':
          CS.out.aEgo = 0.

        def step(request, apply_fault=False, controller=controller, control=control, CS=CS, parser=parser,
                 fault=fault, econ=econ):
          control.actuators.accel = request
          for _ in range(2):
            now = 1_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
            if apply_fault:
              if fault == 'can':
                CS.out.canValid = False
              elif fault in ('gas_pedal', 'brake_pedal'):
                setattr(CS.out, 'gasPressed' if fault == 'gas_pedal' else 'brakePressed', True)
              elif fault == 'brake_feedback':
                CS.odyssey_computer_braking = True
              elif fault == 'pressure':
                CS.odyssey_user_brake = .03125
              elif fault == 'invalid_pressure':
                CS.odyssey_user_brake = math.nan
              elif fault == 'invalid_response':
                CS.out.aEgo = math.nan
              elif fault == 'gear':
                CS.odyssey_target_gear = 8
              elif fault == 'activity':
                CS.odyssey_shift_activity = 126
              elif fault == 'mode':
                CS.out.ecoMode = not econ
              elif fault == 'pose':
                control.orientationNED = []
              elif fault == 'inactive':
                control.longActive = False
              elif fault == 'stopping':
                control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
              elif fault in ('gear_age', 'brake_age'):
                setattr(CS, 'odyssey_target_gear_ts_nanos' if fault == 'gear_age' else 'odyssey_computer_braking_ts_nanos', now - 60_000_000)
            output, sends = controller.update(control.as_reader(), CS, now)
            packets = [p for p in sends if p[0] == 0x1DF and p[2] == 1]
            if packets:
              parser.update([(now, packets)])
          return output

        for _ in range(1 if fault == 'positive_offset' else 30):
          step(-.25)
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertFalse(response.requests)
          self.assertFalse(response.error.initialized)
          self.assertEqual(response.integral, 0. if fault == 'positive_offset' else offset)
        if fault not in (None, 'reverse_error', 'large_offset', 'resume_gear', 'resume_activity', 'resume_mode'):
          step(-.5 if fault == 'brake_command' else -.25, apply_fault=True)
          self.assertEqual(response.integral, 0.)
          self.assertEqual(response.correction, 0.)
        else:
          CS.out.aEgo = -.1 if fault == 'reverse_error' else .1
          if fault == 'large_offset':
            CS.out.aEgo = -.1
          elif fault == 'resume_gear':
            CS.odyssey_target_gear = 8
          elif fault == 'resume_activity':
            CS.odyssey_shift_activity = 126
          elif fault == 'resume_mode':
            CS.out.ecoMode = not econ
          request = .5 if fault == 'reverse_error' else .1
          output = step(request)
          base = float(np.interp(request, controller.params.BOSCH_GAS_LOOKUP_BP, controller.params.BOSCH_GAS_LOOKUP_V))
          self.assertEqual(len(response.requests), 0 if fault == 'resume_mode' else 1)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(output.accel, request)
          self.assertAlmostEqual(output.gas, base + response.correction, delta=.0001)
          if fault in ('resume_gear', 'resume_activity', 'resume_mode'):
            self.assertEqual(response.correction, 0.)
            self.assertEqual(response.integral, 0.)
          elif fault is None:
            self.assertEqual(response.correction, offset)
            self.assertLess(parser.vl['ACC_CONTROL']['GAS_COMMAND'], base)
          else:
            self.assertGreater(response.correction, offset)
            self.assertLessEqual(response.correction, 0.)
          if fault == 'large_offset':
            self.assertGreaterEqual(response.correction, -base)
            self.assertGreater(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0.)
            for _ in range(math.ceil(base / ODYSSEY_RESPONSE_SLEW_COUNTS)):
              output = step(request)
            self.assertGreaterEqual(output.gas, base)

  def test_gas_response_corrects_residual_during_falling_grade(self):
    for achieved in (-.3, .3):
      with self.subTest(achieved=achieved):
        response = OdysseyGasResponse()
        corrections = []
        for frame in range(ODYSSEY_RESPONSE_DELAY_FRAMES * 4):
          previous = response.correction
          correction = response.update(0., achieved, .06 - frame * .0005, 20., 6, True)
          self.assertLessEqual(abs(correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          corrections.append(correction)
        if achieved < 0.:
          self.assertTrue(all(c > 0. for c in corrections[ODYSSEY_RESPONSE_DELAY_FRAMES:]))
        else:
          self.assertLess(corrections[-1], -ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * achieved)

  def test_gas_response_does_not_reintroduce_excess_when_grade_falls(self):
    # The illustrative plant keeps its required correction as the grade changes.
    for gain in (.001, .003):
      with self.subTest(gain=gain):
        response = OdysseyGasResponse()
        achieved = .26
        delay = deque([achieved] * ODYSSEY_RESPONSE_DELAY_FRAMES)
        errors = []
        for frame in range(2200):
          pitch = .04 - max(frame - 2000, 0) * .0005
          correction = response.update(.2, achieved, pitch, 20., 6, True)
          delay.append(.26 + gain * correction)
          achieved += (delay.popleft() - achieved) * .02 / (.15 + .02)
          if frame >= 2000:
            errors.append(abs(.2 - achieved))
        self.assertLess(max(errors), .003)

  def test_gas_response_rejects_stale_lead_request(self):
    response = OdysseyGasResponse()
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES):
      assert response.update(0.3, -0.3, 0.06, 20.0, 1, True) == 0.0
    assert response.update(-0.3, -0.3, 0.06, 20.0, 1, True) == 0.0

  def test_gas_response_does_not_reintroduce_excess_after_grade_transition(self):
    # Illustrative delayed propulsion with correct grade feedforward and a fixed gas-map bias.
    # A transient uphill shortfall does not mean the learned reduction became invalid.
    def run(observe_grade):
      response = OdysseyGasResponse()
      grade = 9.81 * math.sin(.04)
      propulsion = .2 + grade
      achieved = .5
      delay = deque([propulsion] * 25)
      errors = []
      for frame in range(4000):
        pitch = .04 + .04 * min(max(frame - 2000, 0) * .02, 4.)
        grade = 9.81 * math.sin(pitch)
        correction = response.update(.2, achieved, pitch if observe_grade else .04, 20., 6, True,
                                     limits=(-600., 600.))
        delay.append(.2 + grade + .001 * correction)
        propulsion += (delay.popleft() - propulsion) * .02 / (.15 + .02)
        achieved = propulsion + .3 - grade
        if frame >= 2200:
          errors.append(achieved - .2)
      return max(errors), sum(abs(e) for e in errors[-50:]) / 50

    reference_excess, reference_settled = run(False)
    excess, settled = run(True)
    self.assertLessEqual(excess, reference_excess + .003)
    self.assertLess(reference_settled, .003)
    self.assertLess(settled, .003)

  def test_gas_feedback_uses_fresh_received_target_gear_through_drive_shifts(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    packer = CANPacker(dbc)
    for speed, blocked in product((0., 2., 20.), (None, 'last_fresh', 'missing', 'stale', 'future', 'invalid_can', 'neutral', 'reverse')):
      with self.subTest(speed=speed, blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        CS = CarState(CP)
        parsers = CS.get_can_parsers(CP)
        output_parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .2
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        for frame in range(82):
          now = 1_000_000_000 + frame * 10_000_000
          target = 6 if frame < 80 else 7
          stamp = now - 5_000_000
          if frame >= 80:
            target = 0 if blocked == 'neutral' else 13 if blocked == 'reverse' else target
            stamp = {'last_fresh': now - 59_999_999, 'stale': now - 60_000_000, 'future': now + 1}.get(blocked, stamp)
          parsers[Bus.pt].update([(stamp, [packer.make_can_msg('GEARBOX_AUTO', 1,
                                     {'TRANS_TARGET_GEAR': target, 'GEAR_SHIFTER': 4}),
                                         packer.make_can_msg('VSA_STATUS', 1, {})])])
          state = CS.update(parsers)
          state.vEgo = speed
          state.aEgo = 0.
          state.canValid = not (frame >= 80 and blocked == 'invalid_can')
          CS.out = state
          if frame >= 80 and blocked == 'missing':
            CS.odyssey_target_gear_ts_nanos = 0
          _, sends = controller.update(control.as_reader(), CS, now)
          output_parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(str(state.gearShifter), 'drive')
          self.assertAlmostEqual(output_parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], .2, delta=.01)
          self.assertEqual(output_parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertGreater(output_parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
          if frame == 78:
            self.assertGreater(controller.odyssey_gas_response.correction, 0)
            self.assertEqual(len(controller.odyssey_gas_response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
          if frame >= 80:
            self.assertEqual(len(controller.odyssey_gas_response.requests), 1 if blocked in (None, 'last_fresh') else 0)
            if blocked not in (None, 'last_fresh'):
              self.assertEqual(controller.odyssey_gas_response.correction, 0)

  def test_gas_feedback_does_not_compare_across_received_transmission_activity(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for speed, changed, achieved in product((0., 2., 20.), (False, True), (0., -.5)):
      with self.subTest(speed=speed, changed=changed, achieved=achieved):
        packer = CANPacker(dbc)
        CS = CarState(CP)
        parsers = CS.get_can_parsers(CP)
        controller = CarController({Bus.pt: dbc}, CP)
        wire = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .2
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        for frame in range(134):
          now = 1_000_000_000 + frame * 10_000_000
          activity = 110 if changed and frame >= 80 else 102
          parsers[Bus.pt].update([(now - 5_000_000, [packer.make_can_msg('GEARBOX_AUTO', 1,
                                     {'TRANS_TARGET_GEAR': 6, 'TRANS_SHIFT_ACTIVITY': activity, 'GEAR_SHIFTER': 4}),
                                                   packer.make_can_msg('VSA_STATUS', 1, {})])])
          state = CS.update(parsers)
          state.vEgo, state.aEgo, state.canValid = speed, achieved, True
          CS.out = state
          if frame > 0:
            self.assertEqual(CS.odyssey_target_gear, 6)
            self.assertEqual(CS.odyssey_shift_activity, activity)
            self.assertEqual(CS.odyssey_target_gear_ts_nanos, now - 5_000_000)
          previous = controller.odyssey_gas_response.correction
          _, sends = controller.update(control.as_reader(), CS, now)
          if frame % 2 or frame == 0:
            continue
          wire.update([(now, sends)])
          self.assertAlmostEqual(wire.vl['ACC_CONTROL']['ACCEL_COMMAND'], .2, delta=.01)
          self.assertEqual(wire.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertGreater(wire.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
          response = controller.odyssey_gas_response
          self.assertLessEqual(abs(response.correction - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)
          if frame == 78:
            self.assertGreater(response.correction, ODYSSEY_RESPONSE_MAX_COUNTS if achieved < 0. else 40.)
          if frame == 80:
            self.assertEqual(len(response.requests), 1 if changed else ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
            if changed:
              self.assertEqual(response.correction, previous)
              self.assertEqual(response.integral, response.correction)
            else:
              self.assertGreater(response.correction, previous)
          if frame == 128 and changed:
            self.assertEqual(len(response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES)
            self.assertGreater(response.correction, 40.)
            self.assertEqual(response.integral, response.correction)
          if frame == 130:
            self.assertGreater(response.correction, 0.)
            if changed:
              self.assertGreaterEqual(response.correction, previous)

  def test_odyssey_low_speed_feedback_is_bounded_and_survives_speed_entry(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]

    def run(request, achieved, speed):
      controller = CarController({Bus.pt: dbc}, CP)
      parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
      control = structs.CarControl()
      control.enabled = True
      control.longActive = True
      control.actuators.accel = request
      control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
      control.orientationNED = [0.0, 0.0, 0.0]
      state = structs.CarState()
      state.vEgo = speed
      state.aEgo = achieved
      state.canValid = True
      CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                           odyssey_car_gas=math.nan,
                           odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=3,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)

      def step(frame):
        CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = frame * 10_000_000
        _, sends = controller.update(control.as_reader(), CS, frame * 10_000_000)
        messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
        if messages:
          parser.update([(frame * 10_000_000, messages)])
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], request, delta=0.01)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
        return parser.vl['ACC_CONTROL']['GAS_COMMAND']

      values = [step(frame) for frame in range(100)]
      return controller, state, step, values

    # Gas response follows the tracking error through launch and the domain speed boundary.
    for speed in (0., 2., 4.9, 5., 7.):
      with self.subTest(speed=speed):
        _, _, _, baseline = run(.75, .75, speed)
        for achieved in (.45, 1.05):
          controller, state, step, values = run(.75, achieved, speed)
          response = controller.odyssey_gas_response
          self.assertEqual(len(response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
          if achieved < .75:
            self.assertGreater(values[-1], baseline[-1] + 40)
            self.assertEqual(values[:52], baseline[:52])
          else:
            self.assertLess(values[-1], baseline[-1] - 40)
          integral = response.integral
          state.vEgo = 5.
          self.assertLessEqual(abs(step(100) - values[-1]), ODYSSEY_RESPONSE_SLEW_COUNTS)
          self.assertEqual(len(response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
          self.assertLess(abs(response.integral - integral), 2.)

    moderate, state, step, values = run(0.75, 1.05, 7.0)
    bp, gas_values = moderate.params.BOSCH_GAS_LOOKUP_BP, moderate.params.BOSCH_GAS_LOOKUP_V
    mapped = gas_values[0] + (.75 - bp[0]) / (bp[-1] - bp[0]) * (gas_values[-1] - gas_values[0])
    self.assertGreaterEqual(moderate.odyssey_gas_response.correction, -mapped)
    state.vEgo = 8.0
    self.assertLessEqual(abs(step(100) - values[-1]), 10)

    high, state, step, values = run(.1, -.6, 20.0)
    self.assertGreater(high.odyssey_gas_response.correction, ODYSSEY_RESPONSE_MAX_COUNTS)
    self.assertLessEqual(high.odyssey_gas_response.integral, ODYSSEY_RESPONSE_MAX_COUNTS)
    self.assertLess(max(values), CarControllerParams(CP).BOSCH_GAS_LOOKUP_V[-1])
    state.aEgo = .1
    for frame in range(100, 200):
      step(frame)
    self.assertLessEqual(high.odyssey_gas_response.correction, ODYSSEY_RESPONSE_MAX_COUNTS)

    for request in (1.2, 1.6, 1.95, 2.0):
      with self.subTest(request=request):
        _, _, _, uncorrected = run(request, request, 7.0)
        high, state, step, values = run(request, request + .3, 7.0)
        self.assertLess(high.odyssey_gas_response.correction, -40.)
        self.assertLess(values[-1], uncorrected[-1] - 40)
        state.vEgo = 8.0
        self.assertLessEqual(abs(step(100) - values[-1]), ODYSSEY_RESPONSE_SLEW_COUNTS)

        high, _, step, values = run(request, request - .3, 7.0)
        values.extend(step(frame) for frame in range(100, 300))
        bp, gas_values = high.params.BOSCH_GAS_LOOKUP_BP, high.params.BOSCH_GAS_LOOKUP_V
        feedforward_max = gas_values[-1]
        ceiling = high.params.BOSCH_GAS_MAX
        mapped = gas_values[0] + (request - bp[0]) / (bp[-1] - bp[0]) * (feedforward_max - gas_values[0])
        self.assertLessEqual(max(values), ceiling)
        self.assertLessEqual(high.odyssey_gas_response.correction, ceiling - mapped + 1e-6)
        self.assertLessEqual(high.odyssey_gas_response.integral, ceiling - mapped + 1e-6)
        if request in (1.2, 1.6):
          self.assertGreater(high.odyssey_gas_response.correction, ODYSSEY_RESPONSE_MAX_COUNTS)
        if request == 2.0:
          self.assertGreater(values[-1], feedforward_max)
          self.assertLessEqual(values[-1], ceiling)
          self.assertGreater(high.odyssey_gas_response.correction, 0.)
        else:
          self.assertGreater(high.odyssey_gas_response.correction, 0.)

  def test_gas_response_feedback_uses_bosch_gas_max_headroom_above_feedforward(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    config = CP.safetyConfigs[-1]

    def run_case(request, achieved, pitch=0.0, vego=2.5, frames=200):
      controller = CarController({Bus.pt: dbc}, CP)
      parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
      safety = libsafety_py.libsafety
      self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
      safety.init_tests()
      safety.set_controls_allowed(True)
      state = structs.CarState(vEgo=vego, aEgo=achieved, canValid=True, ecoModeValid=True, ecoMode=False)
      control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., pitch, 0.])
      control.actuators.accel = request
      control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
      CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                           odyssey_car_gas=math.nan,
                           odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=1,
                           odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
      values = []
      for frame in range(frames):
        now = 1_000_000_000 + frame * 10_000_000
        CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
        _, sends = controller.update(control.as_reader(), CS, now)
        for addr, dat, src in sends:
          if addr == 0x1DF and src == 1:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)))
            parser.update([(now, [(addr, dat, src)])])
            values.append(parser.vl['ACC_CONTROL']['GAS_COMMAND'])
      return controller, state, control, CS, parser, safety, values

    # Case A: zero tracking error keeps GAS_COMMAND at feedforward 1600 without spurious feedback above 1600.
    _, _, _, _, _, _, exact_values = run_case(2.0, 2.0, vego=2.5, frames=200)
    self.assertEqual(exact_values[-1], 1600)

    # Case B: launch shortfall (req=2.0, aEgo=1.2) smoothly uses feedback headroom >1600 up to <=2000 and withdraws when caught up.
    controller, state, control, CS, parser, safety, shortfall_values = run_case(2.0, 1.2, vego=2.5, frames=200)
    self.assertEqual(shortfall_values[:ODYSSEY_RESPONSE_DELAY_FRAMES + 1], [1600] * (ODYSSEY_RESPONSE_DELAY_FRAMES + 1))
    self.assertGreater(shortfall_values[-1], 1600)
    self.assertLessEqual(max(shortfall_values), 2000)

    state.aEgo = 2.0
    withdrawal_values = []
    for frame in range(200, 320):
      now = 1_000_000_000 + frame * 10_000_000
      CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
      _, sends = controller.update(control.as_reader(), CS, now)
      for addr, dat, src in sends:
        if addr == 0x1DF and src == 1:
          self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)))
          parser.update([(now, [(addr, dat, src)])])
          withdrawal_values.append(parser.vl['ACC_CONTROL']['GAS_COMMAND'])
    self.assertLess(withdrawal_values[-1], shortfall_values[-1])
    self.assertGreaterEqual(withdrawal_values[-1], 1600)

    # Case C: steep uphill shortfall never exceeds 2000 and passes Panda safety.
    _, _, _, _, _, _, steep_values = run_case(2.0, 1.0, pitch=0.07, vego=2.5, frames=250)
    self.assertGreater(max(steep_values), 1600)
    self.assertLessEqual(max(steep_values), 2000)

  def test_road_speed_coast_stays_neutral_while_active_gas_keeps_continuity(self):
    self.assertEqual(odyssey_command_domains(0.01, 20.0), (True, False))
    self.assertEqual(odyssey_command_domains(-0.10, 20.0), (False, False))
    self.assertEqual(odyssey_command_domains(-0.11, 20.0), (False, False))
    self.assertEqual(odyssey_command_domains(-0.11, 20.0, previous_gas=True), (True, False))
    self.assertEqual(odyssey_command_domains(-0.20, 20.0, previous_gas=True), (False, False))
    self.assertEqual(odyssey_command_domains(-0.05, 20.0, previous_brake=True), (False, True))
    self.assertEqual(odyssey_command_domains(-0.05, 4.0), (False, True))

  def test_brake_domain_follows_acceleration_relative_to_coast(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    controller.odyssey_brake_selected = True
    controller.odyssey_pitch.x = -0.03
    controller.odyssey_coast_response.drag[7] = 0.3 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.03)
    control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -0.03, 0.])
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState(vEgo=20., aEgo=0., canValid=True)
    CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0., odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0,
                         odyssey_target_gear=7, odyssey_target_gear_ts_nanos=0,
                         odyssey_user_brake=0., odyssey_computer_braking=True, odyssey_computer_braking_ts_nanos=0)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    for request in (0., 0.05, 0.1, 0.4):
      control.actuators.accel = request
      for _ in range(2):
        now = 1_000_000_000 + controller.frame * 10_000_000
        CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
        output, sends = controller.update(control.as_reader(), CS, now)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
      signals = parser.vl['ACC_CONTROL']
      self.assertAlmostEqual(signals['ACCEL_COMMAND'], request, delta=.01)
      self.assertAlmostEqual(output.accel, request, delta=.01)
      self.assertEqual(signals['BRAKE_REQUEST'], request < 0.3)
      if request < 0.3:
        self.assertEqual(signals['GAS_COMMAND'], -30000)
      else:
        self.assertEqual(signals['GAS_COMMAND'], -30000)
        CS.odyssey_computer_braking = False
        for _ in range(2):
          now += 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        self.assertGreater(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)

  def test_passive_coast_forecast_preserves_calibration_and_discards_ineligible_samples(self):
    response = OdysseyCoastResponse()
    for frame in range(0, 50, 2):
      self.assertIsNone(response.update(frame, 7, 0.0, 9.0, True, True))
    self.assertFalse(response.drag)
    for frame, accel in zip(range(50, 60, 2), [0.25, 0.24, 3.0, 0.26, 0.27], strict=True):
      self.assertIsNone(response.update(frame, 7, 0.0, accel, True, True))
    self.assertAlmostEqual(response.drag[7], 0.26)
    self.assertFalse(response.samples)
    updates = {60: 0.28, 70: 0.26, 80: 0.25, 90: 0.29, 100: 0.27, 110: 0.28, 120: 0.26, 130: 0.27}
    for frame in range(60, 140, 2):
      self.assertAlmostEqual(response.update(frame, 7, 0.0, updates.get(frame, 9.0), True, True), 0.26)
    self.assertAlmostEqual(response.update(140, 7, 0.0, 0.28, True, True), 0.26)
    self.assertAlmostEqual(response.update(142, 7, 0.0, -3.0, False, True), 0.27)
    drag = response.drag.copy()
    self.assertAlmostEqual(response.update(150, 7, 0.0, -3.0, False, True), 0.27)
    self.assertEqual(response.drag, drag)
    for frame in range(152, 200, 2):
      self.assertIsNone(response.update(frame, 8, 0.0, 0.0, True, True))
    # A known gear keeps its prior forecast while new coast observations settle.
    for frame in range(200, 250, 2):
      self.assertAlmostEqual(response.update(frame, 7, 0.0, 9.0, True, True), 0.27)
    self.assertAlmostEqual(response.update(250, 7, 0.0, 9.0, True, True), 0.27)
    self.assertTrue(response.samples)
    self.assertIsNone(response.update(252, 7, 0.0, 0.0, False, False))
    self.assertEqual(response.drag, drag)
    self.assertFalse(response.samples)
    self.assertIsNone(response.coast_start)
    self.assertIsNone(response.gear)
    self.assertAlmostEqual(response.update(254, 7, 0.0, -3.0, False, True), 0.27)
    self.assertIsNone(response.update(256, 8, 0.0, -3.0, False, True))
    for gear in (0, 13):
      self.assertIsNone(response.update(258, gear, 0.0, -3.0, True, True))
      self.assertEqual(response.drag, drag)
      self.assertFalse(response.samples)
      self.assertIsNone(response.coast_start)
      self.assertIsNone(response.gear)
      self.assertAlmostEqual(response.update(260, 7, 0.0, -3.0, False, True), 0.27)
    for index in range(3):
      for invalid in (math.nan, math.inf):
        values = [7, 0.0, 0.0]
        values[index] = invalid
        response.drag = drag.copy()
        self.assertIsNone(response.update(262, *values, True, True))
        self.assertFalse(response.drag)
    response.reset()
    self.assertFalse(response.drag)

  def test_nonnegative_brake_hold_does_not_learn_its_response_as_coast(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request in (0.0, 0.03, 0.08):
      with self.subTest(request=request):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_pitch.x = -0.02
        for frame in range(0, 100, 2):
          controller.odyssey_coast_response.update(frame, 7, -0.02, 0.1, True, True)
        controller.frame = 100
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -0.02, 0.])
        control.actuators.accel = request
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=22., aEgo=-0.05, canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=119, odyssey_target_gear=7,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(100, 302):
          if frame == 300:
            control.actuators.accel = 0.15
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          if frame % 2:
            continue
          signals = parser.vl['ACC_CONTROL']
          self.assertEqual(signals['BRAKE_REQUEST'], frame < 300)
          self.assertAlmostEqual(signals['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
          if frame < 300:
            self.assertEqual(signals['GAS_COMMAND'], -30000)
          else:
            self.assertGreater(signals['GAS_COMMAND'], 0)

  def test_nonnegative_brake_hold_requires_qualified_coast(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    faults = ('invalid_can', 'missing_gear', 'stale_gear', 'future_gear', 'missing_brake', 'stale_brake',
              'future_brake', 'missing_gas', 'stale_gas', 'future_gas', 'pose', 'gas_pedal', 'brake_pedal',
              'inactive', 'stopping', 'low_speed', 'high_speed', 'no_history', 'unknown_gear', 'gear_change', 'forecast', 'no_brake')
    for fault in (None, *faults):
      with self.subTest(fault=fault):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_brake_selected = fault != 'no_brake'
        controller.odyssey_pitch.x = -0.03
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.drag[7] = 0.3 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.03)
        controller.odyssey_brake_response_error.x = .3
        control = structs.CarControl(enabled=True, longActive=fault != 'inactive', orientationNED=[0., -0.03, 0.])
        control.actuators.accel = .05
        control.actuators.longControlState = (structs.CarControl.Actuators.LongControlState.stopping if fault == 'stopping'
                                              else structs.CarControl.Actuators.LongControlState.pid)
        state = structs.CarState(vEgo=20., aEgo=0., canValid=fault != 'invalid_can',
                                 gasPressed=fault == 'gas_pedal', brakePressed=fault == 'brake_pedal')
        now = 1_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_engine_torque_ts_nanos=now - 5_000_000, odyssey_shift_activity=0,
                             odyssey_target_gear=7, odyssey_target_gear_ts_nanos=now - 5_000_000,
                             odyssey_user_brake=0., odyssey_computer_braking=True, odyssey_computer_braking_ts_nanos=now - 5_000_000)
        if fault == 'pose':
          control.orientationNED = []
        elif fault in ('low_speed', 'high_speed'):
          state.vEgo = 4.9 if fault == 'low_speed' else 35.1
        elif fault == 'no_history':
          controller.odyssey_coast_response.drag.clear()
        elif fault == 'unknown_gear':
          CS.odyssey_target_gear = 8
        elif fault == 'gear_change':
          CS.odyssey_target_gear = 8
          controller.odyssey_coast_response.drag[8] = controller.odyssey_coast_response.drag[7]
        elif fault == 'forecast':
          controller.odyssey_coast_response.drag[7] -= .3
        elif fault and fault.split('_')[0] in ('missing', 'stale', 'future'):
          age, signal = fault.split('_')
          name = {'gear': 'odyssey_target_gear_ts_nanos', 'brake': 'odyssey_computer_braking_ts_nanos',
                  'gas': 'odyssey_engine_torque_ts_nanos'}[signal]
          setattr(CS, name, {'missing': 0, 'stale': now - 60_000_000, 'future': now + 1}[age])
        _, sends = controller.update(control.as_reader(), CS, now)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], fault in (None, 'gear_change'))
        if fault == 'gear_change':
          self.assertLessEqual(controller.odyssey_brake_response_error.x, .05)
        elif fault not in (None, 'forecast'):
          self.assertEqual(controller.odyssey_brake_response_error.x, 0.)

  def test_brake_hold_ignores_a_transient_acceleration_shortfall(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for eco_mode in (False, True):
      with self.subTest(eco_mode=eco_mode):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_eco_mode = eco_mode
        controller.frame = 100
        controller.odyssey_pitch.x = -0.02
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 50
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.drag[7] = 0.3 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.02)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -0.02, 0.])
        control.actuators.accel = .15
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=.15, canValid=True, ecoMode=eco_mode, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=119, odyssey_target_gear=7,
                             odyssey_user_brake=.015625, odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        # A brief wheel-derived acceleration dip must not interrupt a followed, positive brake hold.
        for aego in [.15] * 100 + [-.15] * 2 + [.15] * 100:
          state.aEgo = aego
          now = 1_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], .15, delta=.01)

  def test_brake_hold_yields_to_positive_acceleration_shortfall(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for eco_mode, blocked in product((False, True),
                                    (None, 'braking', 'pressure', 'missing_pressure', 'gas', 'settling',
                                     'missing_start', 'response', 'zero', 'negative')):
      with self.subTest(eco_mode=eco_mode, blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_eco_mode = eco_mode
        controller.frame = 100
        controller.odyssey_pitch.x = -0.02
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.drag[7] = 0.3 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.02)
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = None if blocked == 'missing_start' else 52 if blocked == 'settling' else 50
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -0.02, 0.])
        control.actuators.accel = {'zero': 0., 'negative': -0.1}.get(blocked, .15)
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=.1 if blocked == 'response' else control.actuators.accel - .3,
                                 canValid=True, ecoMode=eco_mode, ecoModeValid=True)
        now = 1_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=1. if blocked == 'gas' else 0., odyssey_shift_activity=119, odyssey_target_gear=7,
                             odyssey_user_brake={'pressure': .03125, 'missing_pressure': math.nan}.get(blocked, .015625),
                             odyssey_computer_braking=blocked == 'braking', odyssey_engine_torque_ts_nanos=now - 5_000_000,
                             odyssey_target_gear_ts_nanos=now - 5_000_000, odyssey_computer_braking_ts_nanos=now - 5_000_000)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        # Sustained shortfall still releases; a single sample does not establish the response.
        for _ in range(1 if blocked in ('zero', 'negative') else 100):
          if blocked == 'settling':
            controller.odyssey_brake_start_frame = controller.frame - 48
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          output, sends = controller.update(control.as_reader(), CS, now)
          messages = [msg for msg in sends if msg[0] == 0x1DF]
          parser.update([(now, messages)])
          signals = parser.vl['ACC_CONTROL']
          if not signals['BRAKE_REQUEST']:
            break
          now += 10_000_000
        released = blocked in (None, 'braking', 'pressure')
        self.assertEqual(signals['BRAKE_REQUEST'], not released)
        self.assertEqual(signals['GAS_COMMAND'] == -30000, blocked is not None)
        self.assertAlmostEqual(signals['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
        self.assertAlmostEqual(output.accel, control.actuators.accel, delta=.01)
        self.assertAlmostEqual(controller.odyssey_coast_response.drag[7],
                               0.3 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.02))
        if released:
          checked_messages = list(messages)
          if blocked is None:
            self.assertIsNone(controller.odyssey_brake_start_frame)
          else:
            self.assertEqual(controller.odyssey_brake_start_frame, 50)
            # Releasing the command must still wait for received brake feedback before gas.
            CS.odyssey_computer_braking = False
            CS.odyssey_user_brake = 0.
            for _ in range(2):
              now += 10_000_000
              CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
              _, sends = controller.update(control.as_reader(), CS, now)
              messages = [msg for msg in sends if msg[0] == 0x1DF]
              checked_messages.extend(messages)
              parser.update([(now, messages)])
            self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
            self.assertGreater(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
          safety = libsafety_py.libsafety
          config = CP.safetyConfigs[-1]
          self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
          safety.init_tests()
          safety.set_controls_allowed(True)
          for addr, dat, bus in checked_messages:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))

  def test_first_coast_estimate_does_not_import_code_in_the_control_loop(self):
    result = subprocess.run([sys.executable, "-c", """
import sys
from opendbc.car.honda.carcontroller import OdysseyCoastResponse

response = OdysseyCoastResponse()
for frame in range(0, 58, 2):
  response.update(frame, 7, 0.0, -0.2, True, True)
assert not response.drag
loaded = set(sys.modules)
assert response.update(58, 7, 0.0, -0.2, True, True) is None
assert not set(sys.modules) - loaded, sorted(set(sys.modules) - loaded)
assert response.update(60, 7, 0.0, -0.2, True, True) == -0.2
"""], capture_output=True, text=True)
    self.assertEqual(result.returncode, 0, result.stderr)

  def test_passive_coast_forecast_tracks_changed_response_without_learning_an_outlier(self):
    response = OdysseyCoastResponse()
    for frame in range(0, 100, 2):
      response.update(frame, 7, 0.0, -0.15, True, True)
    for frame in range(100, 182, 2):
      response.update(frame, 7, 0.0, 0.30, True, True)
    self.assertAlmostEqual(response.update(182, 7, 0.0, 3.0, True, True), 0.30)
    self.assertAlmostEqual(response.update(190, 7, 0.0, 3.0, True, True), 0.30)
    for frame in range(192, 260, 2):
      self.assertAlmostEqual(response.update(frame, 7, 0.0, -3.0, False, True), 0.30)

  def test_incomplete_coast_samples_cannot_bridge_interrupted_observations(self):
    for interruption in ('controlled', 'gear', 'invalid'):
      with self.subTest(interruption=interruption):
        response = OdysseyCoastResponse()
        for frame in range(0, 56, 2):
          self.assertIsNone(response.update(frame, 7, 0., -.4, True, True))
        self.assertNotIn(7, response.drag)
        response.update(56, 8 if interruption == 'gear' else 7, 0., -.4,
                        interruption != 'controlled', interruption != 'invalid')
        for frame in range(3600, 3660, 2):
          self.assertIsNone(response.update(frame, 7, 0., 3. if frame == 3658 else .1, True, True))
        self.assertAlmostEqual(response.update(3660, 7, 0., .1, True, True), .1)
        self.assertAlmostEqual(response.update(3662, 7, 0., 3., False, True), .1)

  def test_new_coast_uses_fresh_observations_while_retaining_its_prior_forecast(self):
    response = OdysseyCoastResponse()
    for frame in range(0, 100, 2):
      response.update(frame, 7, 0., -.4, True, True)
    self.assertAlmostEqual(response.update(100, 7, 0., 3., False, True), -.4)
    for frame in range(200, 332, 2):
      self.assertEqual(response.update(frame, 7, 0., .1, True, True), -.4)
    self.assertAlmostEqual(response.update(332, 7, 0., .1, True, True), .1)

  def test_downhill_gas_release_requires_response_and_preserves_brake_authority(self):
    response = OdysseyGasCoastRelease()
    for frame in range(0, 20, 2):
      self.assertFalse(response.update(frame * 10_000_000, 0.10, 0.30, 25.0, -0.03, 9, 0.09, True, True))
    for frame in range(20, 40, 2):
      self.assertFalse(response.update(frame * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, None, True, True))
    self.assertTrue(response.update(40 * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, 0.09, True, True))
    self.assertEqual(odyssey_command_domains(-0.15, 25.0, previous_gas=True, release_gas=True), (False, False))
    self.assertEqual(odyssey_command_domains(-0.40, 25.0, previous_gas=True, release_gas=True), (False, True))
    self.assertEqual(odyssey_command_domains(-0.15, 4.0, previous_gas=True, release_gas=True), (False, True))
    self.assertTrue(response.update(42 * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, 0.09, False, True))
    self.assertTrue(response.update(44 * 10_000_000, -0.15, -0.11, 25.0, -0.03, 9, 0.09, False, True))
    self.assertFalse(response.update(45 * 10_000_000, -0.15, -0.36, 25.0, -0.03, 9, 0.09, False, True))
    self.assertFalse(response.update(46 * 10_000_000, 0.10, 0.30, 25.0, -0.03, 9, 0.09, True, True))
    self.assertFalse(response.update(48 * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, 0.09, True, False))
    self.assertFalse(response.requests)

  def test_downhill_coast_requires_learned_response_or_prior_gas(self):
    response = OdysseyGasCoastRelease()
    for frame in range(0, 20, 2):
      response.update(frame * 10_000_000, 0.10, 0.30, 25.0, -0.03, 9, 0.09, True, True)
    self.assertFalse(response.update(20 * 10_000_000, -0.15, 0.30, 25.0, 0.03, 9, 0.09, True, True))
    self.assertFalse(response.update(22 * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, None, False, True))
    self.assertTrue(response.update(23 * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, 0.09, False, True))
    self.assertFalse(response.update(24 * 10_000_000, -0.15, 0.30, 25.0, -0.03, 9, 0.09, True, False))

  def test_downhill_coast_follows_positive_demand_and_measured_response(self):
    for request, aego, passive in ((0.35, 0.60, 0.30), (0.05, -0.16, 0.30), (0.05, 0.60, 0.0)):
      response = OdysseyGasCoastRelease()
      self.assertTrue(response.update(0, 0.05, 0.60, 20.0, -0.04, 7, 0.30, True, True))
      self.assertEqual(odyssey_command_domains(0.05, 20.0, previous_gas=True, release_gas=True), (False, False))
      self.assertFalse(response.update(2 * 10_000_000, request, aego, 20.0, -0.04, 7, passive, False, True))
      self.assertEqual(odyssey_command_domains(request, 20.0, release_gas=response.active), (True, False))
    for passive in (None, float("inf"), float("-inf"), float("nan")):
      response = OdysseyGasCoastRelease()
      self.assertFalse(response.update(0, 0.05, 0.60, 20.0, -0.04, 7, passive, True, True, True))

  def test_learned_coast_does_not_pre_activate_gas_below_passive_acceleration(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    CI = CarInterface(CP.copy())
    CI.update([])
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    for frame in range(0, 102, 2):
      controller.odyssey_coast_response.update(frame, 7, 0.0, 0.0, True, True)
    controller.frame = 102
    controller.odyssey_pitch.x = -0.04
    CI.CS.out = structs.CarState(vEgo=20.0, vEgoRaw=20.0, aEgo=0.40, canValid=True)
    CI.CS.odyssey_target_gear = 7
    CI.CS.odyssey_car_gas = 0.0
    control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0.0, -0.04, 0.0],
                                 actuators=structs.CarControl.Actuators(accel=0.15, longControlState=structs.CarControl.Actuators.LongControlState.pid))
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    seen = 0
    for frame in range(6):
      now = 1_000_000_000 + frame * 10_000_000
      CI.CS.odyssey_engine_torque_ts_nanos = now - 5_000_000
      CI.CS.odyssey_target_gear_ts_nanos = now - 5_000_000
      CI.CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
      _, sends = controller.update(control.as_reader(), CI.CS, now)
      if any(addr == 0x1DF for addr, _, _ in sends):
        parser.update([(now, sends)])
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], 0.15)
        seen += 1
    self.assertEqual(seen, 3)
    for frame in range(4):
      now = 1_100_000_000 + frame * 10_000_000
      CI.CS.out.canValid = frame >= 2
      CI.CS.odyssey_engine_torque_ts_nanos = now - 5_000_000
      CI.CS.odyssey_target_gear_ts_nanos = now - (60_000_000 if frame >= 2 else 5_000_000)
      _, sends = controller.update(control.as_reader(), CI.CS, now)
      if any(addr == 0x1DF for addr, _, _ in sends):
        parser.update([(now, sends)])
        self.assertGreater(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], 0.15)

  def test_negative_gas_entry_does_not_interrupt_a_followed_coast(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, passive, stale in product((False, True), (None, -.15, -.11, -.05, .10), (False, True)):
      with self.subTest(econ=econ, passive=passive, stale=stale):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_eco_mode = econ
        controller.odyssey_pitch.x = -.01
        if passive is not None:
          controller.odyssey_coast_response.gear = 6
          controller.odyssey_coast_response.drag[6] = passive + ACCELERATION_DUE_TO_GRAVITY * math.sin(-.01)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -.01, 0.])
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=-.05, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for request in (-.100, -.090, -.070, -.100):
          control.actuators.accel = request
          for _ in range(2):
            now = 1_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
            CS.odyssey_target_gear_ts_nanos = now - (60_000_000 if stale else 0)
            output, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(output.accel, request, delta=1e-6)
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], request, delta=.005)

  def test_prior_coast_forecast_tolerates_small_response_changes(self):
    for request, excess in product((-.1, 0., .1), (.04, 0., -.01, -.19)):
      with self.subTest(request=request, excess=excess):
        response = OdysseyGasCoastRelease()
        self.assertFalse(response.update(0, request, request + excess, 20., -.04, 7, request + .25, True, True))
        self.assertTrue(response.update(20_000_000, request, request + .3, 20., -.04, 7, request + .25, True, True))
        self.assertTrue(response.update(40_000_000, request, request + excess, 20., -.04, 7, request + .25, False, True))
        self.assertEqual(odyssey_command_domains(request, 20., release_gas=response.active), (False, False))

  def test_prior_coast_avoids_gas_pulse_and_yields_to_demand_in_both_modes(self):
    for econ, escape in product((False, True), ('request', 'shortfall', 'mode')):
      with self.subTest(econ=econ, escape=escape):
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
        controller = CarController({Bus.pt: DBC[CP.carFingerprint][Bus.pt]}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=20., aEgo=.09, canValid=True, ecoModeValid=True, ecoMode=econ)
        CS.odyssey_car_gas = CS.odyssey_user_brake = 0.
        CS.odyssey_computer_braking = False
        CS.odyssey_target_gear = 7
        CS.odyssey_shift_activity = 119
        controller.odyssey_eco_mode = econ
        controller.frame = 102
        controller.odyssey_pitch.x = -.04
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.coast_start = 0
        controller.odyssey_coast_response.drag[7] = .35 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-.04)
        self.assertTrue(controller.odyssey_gas_coast_release.update(980_000_000, .2, .5, 20., -.04, 7, .35,
                                                                    True, True, True, True))
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -.04, 0.])
        control.actuators.accel = .2
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(DBC[CP.carFingerprint][Bus.pt], [('ACC_CONTROL', 0)], 1)
        for phase in (0, 1):
          now = 1_000_000_000 + phase * 20_000_000
          controller.frame = 102 + phase * 2
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          if phase:
            if escape == 'request':
              control.actuators.accel = .6
            elif escape == 'shortfall':
              CS.out.aEgo = -.11
            else:
              CS.out.ecoMode = not econ
          output, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(output.accel, control.actuators.accel, delta=.005)
          if phase:
            self.assertGreater(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
          else:
            self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)

  def test_followed_coast_does_not_pulse_gas_near_the_request(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, exhausted, escape in product((False, True), (False, True), ('demand', 'shortfall', 'mode')):
      with self.subTest(econ=econ, exhausted=exhausted, escape=escape):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_eco_mode = econ
        controller.odyssey_pitch.x = -.04
        controller.odyssey_coast_response.gear = 6
        controller.odyssey_coast_response.drag[6] = .23 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-.04)
        controller.odyssey_gas_coast_release.gear = 6
        controller.odyssey_gas_coast_release.active = True
        controller.odyssey_gas_coast_release.exhausted = exhausted
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., -.04, 0.])
        control.actuators.accel = .2
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=.24, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for phase in (0, 1):
          if phase:
            if escape == 'demand':
              control.actuators.accel, state.aEgo = .3, .31
            elif escape == 'shortfall':
              state.aEgo = -.01
            else:
              state.ecoMode = not econ
          for _ in range(2):
            now = 1_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
            output, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'] == -30000, not phase)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          self.assertAlmostEqual(output.accel, control.actuators.accel, delta=1e-6)
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], control.actuators.accel, delta=.005)

  def test_downhill_gas_floor_releases_without_coast_history_only_on_falling_request(self):
    def run(gas_floor, pitch=-0.04, aego=0.4, request=-0.12):
      response = OdysseyGasCoastRelease()
      for frame in range(0, 22, 2):
        response.update(frame * 10_000_000, 0.02, aego, 21.0, pitch, 7, None, True, True, gas_floor)
      return response.update(22 * 10_000_000, request, aego, 21.0, pitch, 7, None, True, True, gas_floor)

    self.assertTrue(run(True))
    self.assertFalse(run(False))
    self.assertFalse(run(True, pitch=0.04))
    self.assertFalse(run(True, aego=-0.1))
    self.assertFalse(run(True, request=0.02))

  def test_gas_coast_fallback_does_not_overstate_the_request_trend(self):
    for slope in (-0.19, -0.21):
      response = OdysseyGasCoastRelease()
      for frame in range(0, 42, 2):
        request = -0.05 + slope * frame * 0.01
        released = response.update(frame * 10_000_000, request, 0.4, 21.0, -0.04, 7, None, True, True, True)
        self.assertEqual(released, slope < -0.20 and frame >= 20)

    response = OdysseyGasCoastRelease()
    for frame in range(0, 22, 2):
      self.assertFalse(response.update(frame * 10_000_000, -0.05, 0.4, 21.0, -0.04, 7, None, True, True, True))
    self.assertFalse(response.update(100 * 10_000_000, -0.10, 0.4, 21.0, -0.04, 7, None, True, True, True))
    self.assertTrue(response.update(102 * 10_000_000, -0.29, 0.4, 21.0, -0.04, 7, None, True, True, True))

  def test_exhausted_gas_command_releases_to_coast_without_requesting_brake(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    control = structs.CarControl()
    control.enabled = True
    control.orientationNED = [0.0, -0.04, 0.0]
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState()
    state.vEgo = 21.0
    state.aEgo = 0.5
    state.canValid = True
    CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0.0,
                         odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)

    for frame in range(260):
      control.longActive = frame >= 100
      control.actuators.accel = 0.1 if frame < 220 else max(-0.14, 0.1 - (frame - 220) * 0.008)
      CS.odyssey_engine_torque_ts_nanos = frame * 10_000_000
      CS.odyssey_target_gear_ts_nanos = frame * 10_000_000
      _, sends = controller.update(control.as_reader(), CS, frame * 10_000_000)
      messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
      if messages:
        parser.update([(frame * 10_000_000, messages)])
      if frame == 220:
        self.assertGreaterEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], 0)
      if frame == 240:
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)

    self.assertFalse(controller.odyssey_coast_response.drag)
    self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
    self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
    self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], -0.14, delta=0.01)

  def test_sustained_zero_gas_excess_releases_before_learning_coast_in_both_modes(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    for econ, mild_request in product((False, True), (-.05, 0., .05)):
      with self.subTest(econ=econ, request=mild_request):
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
        controller = CarController({Bus.pt: DBC[CP.carFingerprint][Bus.pt]}, CP)
        state = structs.CarState(vEgo=20., aEgo=.4, canValid=True, ecoModeValid=True, ecoMode=econ)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = state
        CS.odyssey_car_gas = CS.odyssey_user_brake = 0.
        CS.odyssey_computer_braking = False
        CS.odyssey_target_gear = 7
        CS.odyssey_shift_activity = 119
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(DBC[CP.carFingerprint][Bus.pt], [('ACC_CONTROL', 0)], 1)
        safety = libsafety_py.libsafety
        config = CP.safetyConfigs[-1]
        self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
        safety.init_tests()
        safety.set_controls_allowed(True)
        first_release = None
        for frame in range(384):
          request = .05 if frame < 300 else mild_request if frame < 370 else .6 if frame < 380 else -.4
          control.actuators.accel = request
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          previous_wire_gas = parser.vl['ACC_CONTROL']['GAS_COMMAND']
          history = len(controller.odyssey_gas_response.requests)
          filtered_error = controller.odyssey_gas_response.error.x
          prior_coast = controller.odyssey_coast_response.drag.get(7)
          output, sends = controller.update(control.as_reader(), CS, now)
          if frame % 2:
            continue
          packets = [msg for msg in sends if msg[0] == 0x1DF]
          for addr, dat, bus in packets:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
          parser.update([(now, packets)])
          signals = parser.vl['ACC_CONTROL']
          self.assertAlmostEqual(signals['ACCEL_COMMAND'], request, delta=.005)
          self.assertAlmostEqual(output.accel, request, delta=.005)
          if signals['GAS_COMMAND'] == -30000 and first_release is None:
            first_release = frame
            self.assertEqual(previous_wire_gas, 0)
            self.assertGreater(history, ODYSSEY_RESPONSE_DELAY_FRAMES)
            self.assertLess(filtered_error, -.2)
          if first_release is None or frame < first_release + 2 * ODYSSEY_RESPONSE_DELAY_FRAMES:
            self.assertFalse(controller.odyssey_coast_response.drag)
          if frame == 298:
            self.assertIsNotNone(first_release)
            self.assertTrue(controller.odyssey_gas_coast_release.exhausted)
            # An earlier release can already establish that coast needs braking.
            self.assertEqual(signals['GAS_COMMAND'], -30000)
            self.assertEqual(signals['BRAKE_REQUEST'], int(prior_coast is not None))
          if frame < 370 and prior_coast is None:
            self.assertEqual(signals['BRAKE_REQUEST'], 0)
          if frame == 368 or frame >= 380:
            self.assertEqual((signals['GAS_COMMAND'], signals['BRAKE_REQUEST']), (-30000, 1))
          elif 370 <= frame < 380:
            self.assertGreater(signals['GAS_COMMAND'], 0)
            self.assertEqual(signals['BRAKE_REQUEST'], 0)

  def test_zero_gas_release_rejects_unreliable_or_unsettled_response(self):
    faults = (None, 'can', 'gas_age', 'gear_age', 'brake_age', 'received_gas', 'received_brake', 'pressure',
              'invalid_pressure', 'gas_pedal', 'brake_pedal', 'pose', 'inactive', 'stopping', 'low_speed', 'high_speed',
              'gear', 'activity', 'mode', 'short_history', 'small_error', 'latest_response', 'issued_gas', 'new_domain')
    encoded_commands = (-60., -1., math.nextafter(-.5, -math.inf), -.5, math.nextafter(-.5, math.inf), 0., .25, .49,
                        math.nextafter(math.nextafter(.5, -math.inf), -math.inf), math.nextafter(.5, -math.inf),
                        .5, math.nextafter(.5, math.inf), 1.)
    for request, (fault, issued) in product((-.05, 0., .05),
                                           [(fault, None) for fault in faults] + [('encoding', gas) for gas in encoded_commands]):
      with self.subTest(request=request, fault=fault, issued=issued):
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
        controller = CarController({Bus.pt: DBC[CP.carFingerprint][Bus.pt]}, CP)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=20., aEgo=.4, canValid=True, ecoModeValid=True)
        CS.odyssey_car_gas, CS.odyssey_user_brake = 1., 0.
        CS.odyssey_computer_braking = False
        CS.odyssey_target_gear = 7
        CS.odyssey_shift_activity = 119
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = .05
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(DBC[CP.carFingerprint][Bus.pt], [('ACC_CONTROL', 0)], 1)
        expected_release = fault is None
        for frame in range(301):
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          if frame == 300:
            CS.odyssey_car_gas = 0.
            control.actuators.accel = request
            if issued is not None:
              controller.gas = issued
            packet = CANPacker(DBC[CP.carFingerprint][Bus.pt]).make_can_msg('ACC_CONTROL', 1, {'GAS_COMMAND': controller.gas})
            parser.update([(now - 20_000_000, [packet])])
            wire_gas = parser.vl['ACC_CONTROL']['GAS_COMMAND']
            if issued is None:
              self.assertEqual(wire_gas, 0.)
            else:
              expected_release = wire_gas == 0.
            if fault == 'can':
              CS.out.canValid = False
            elif fault in ('gas_age', 'gear_age', 'brake_age'):
              setattr(CS, {'gas_age': 'odyssey_engine_torque_ts_nanos', 'gear_age': 'odyssey_target_gear_ts_nanos',
                           'brake_age': 'odyssey_computer_braking_ts_nanos'}[fault], now - 60_000_000)
            elif fault == 'received_gas':
              CS.odyssey_car_gas = 1.
            elif fault == 'received_brake':
              CS.odyssey_computer_braking = True
            elif fault in ('pressure', 'invalid_pressure'):
              CS.odyssey_user_brake = .03125 if fault == 'pressure' else math.nan
            elif fault in ('gas_pedal', 'brake_pedal'):
              setattr(CS.out, 'gasPressed' if fault == 'gas_pedal' else 'brakePressed', True)
            elif fault == 'pose':
              control.orientationNED = []
            elif fault == 'inactive':
              control.longActive = False
            elif fault == 'stopping':
              control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
            elif fault in ('low_speed', 'high_speed'):
              CS.out.vEgo = 4.99 if fault == 'low_speed' else 35.01
            elif fault == 'gear':
              CS.odyssey_target_gear = 8
            elif fault == 'activity':
              CS.odyssey_shift_activity = 126
            elif fault == 'mode':
              CS.out.ecoMode = True
            elif fault == 'short_history':
              controller.odyssey_gas_response.clear_observer()
            elif fault == 'small_error':
              controller.odyssey_gas_response.error.x = -.19
            elif fault == 'latest_response':
              CS.out.aEgo = -.1
            elif fault == 'issued_gas':
              controller.gas = 1.
            elif fault == 'new_domain':
              controller.odyssey_gas_selected = False
          controller.update(control.as_reader(), CS, now)
        self.assertEqual(controller.odyssey_gas_coast_release.active, expected_release)
        self.assertEqual(controller.odyssey_gas_coast_release.exhausted, expected_release)

  def test_exhausted_coast_yields_to_response_request_or_invalid_state(self):
    for request, forecast_offset in product((-.1, 0., .1), (None, -.3, .02, .5)):
      forecast = None if forecast_offset is None else request + forecast_offset
      with self.subTest(request=request, forecast=forecast):
        release = OdysseyGasCoastRelease()
        self.assertTrue(release.update(0, request, request + .3, 20., 0., 7, forecast, True, True, True, True, False))
        for frame in range(1, 30):
          excess = .3 if frame < 10 else .19 if frame < 20 else .06
          self.assertTrue(release.update(frame * 20_000_000, request, request + excess, 20., 0., 7, forecast, False, True,
                                         downhill=False))
        now = 600_000_000
        for index, (next_request, achieved, speed, gear, eligible) in enumerate((
          (request, request + .04, 20., 7, True),
          (request, request - .21, 20., 7, True),
          (-.4, request + .3, 20., 7, True),
          (request, request + .3, 4.99, 7, True),
          (request, request + .3, 35.01, 7, True),
          (request, request + .3, 20., 8, True),
          (request, request + .3, 20., 7, False),
        )):
          self.assertTrue(release.update(now, request, request + .3, 20., 0., 7, forecast, True, True, True, True, False))
          self.assertEqual(release.update(now + 20_000_000, next_request, achieved, speed, 0., gear, forecast, False, eligible,
                                         downhill=False), index == 0 and forecast_offset is not None and forecast_offset >= 0.)
          now += 40_000_000

  def test_downhill_coast_waits_for_the_issued_zero_gas_command(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request, achieved, pitch, next_request, expected in (
      (.05, .5, -.03, -.01, (-30000, -30000)),
      (.5, .9, -.02, -.01, (0, -30000)),
    ):
      with self.subTest(request=request):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_pitch.x = pitch
        state = structs.CarState(vEgo=21., aEgo=achieved, canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_target_gear=7, odyssey_shift_activity=119,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., pitch, 0.])
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        observed = []
        for frame in range(154):
          control.actuators.accel = request if frame < 150 else next_request
          # Isolate the issued-command edge from earlier idle-gas exhaustion.
          CS.odyssey_car_gas = float(frame < 150)
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, sends)])
          if frame >= 150 and frame % 2 == 0:
            signals = parser.vl['ACC_CONTROL']
            observed.append(signals['GAS_COMMAND'])
            self.assertEqual(signals['BRAKE_REQUEST'], 0)
            self.assertAlmostEqual(signals['ACCEL_COMMAND'], next_request, delta=.005)
        self.assertFalse(controller.odyssey_coast_response.drag)
        self.assertEqual(tuple(observed), expected)

  def test_manual_coast_estimate_is_ready_at_longitudinal_engagement(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for blocked in (None, 'interrupted_gas', 'interrupted_brake', 'idle_stop', 'gas_pedal', 'brake_pedal',
                    'received_gas', 'computer_brake', 'pressure', 'missing_pressure',
                    'stale_gas', 'stale_gear', 'stale_brake', 'invalid_can', 'invalid_pose', 'invalid_gear',
                    'low_speed', 'high_speed', 'unsettled', 'active_non_pid'):
      with self.subTest(blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        control = structs.CarControl(enabled=True, longActive=blocked == 'active_non_pid', orientationNED=[0., -.02, 0.])
        state = structs.CarState(vEgo={'low_speed': 7.9, 'high_speed': 35.1}.get(blocked, 20.),
                                 aEgo=.3, canValid=blocked != 'invalid_can',
                                 gasPressed=blocked == 'gas_pedal', brakePressed=blocked == 'brake_pedal')
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=1. if blocked == 'received_gas' else 0., odyssey_shift_activity=119,
                             odyssey_target_gear=0 if blocked == 'invalid_gear' else 7,
                             odyssey_user_brake={'pressure': .03125, 'missing_pressure': math.nan}.get(blocked, .015625),
                             odyssey_computer_braking=blocked == 'computer_brake')
        if blocked == 'invalid_pose':
          control.orientationNED = []
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

        def step(stale=None, controller=controller, control=control, CS=CS, parser=parser):
          now = 1_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = now - (61_000_000 if stale == 'stale_gas' else 5_000_000)
          CS.odyssey_target_gear_ts_nanos = now - (61_000_000 if stale == 'stale_gear' else 5_000_000)
          CS.odyssey_computer_braking_ts_nanos = now - (61_000_000 if stale == 'stale_brake' else 5_000_000)
          output, sends = controller.update(control.as_reader(), CS, now)
          messages = [msg for msg in sends if msg[0] == 0x1DF]
          parser.update([(now, messages)])
          return output, messages

        for _ in range(20 if blocked == 'unsettled' else 200):
          _, messages = step(blocked)
          if messages:
            signals = parser.vl['ACC_CONTROL']
            self.assertEqual(signals['BRAKE_REQUEST'], 0)
            self.assertEqual(signals['GAS_COMMAND'], -30000)
            self.assertEqual(signals['ACCEL_COMMAND'], 0)
        learned = blocked in (None, 'interrupted_gas', 'interrupted_brake', 'idle_stop')
        self.assertEqual(bool(controller.odyssey_coast_response.drag), learned)
        if blocked in ('interrupted_gas', 'interrupted_brake', 'idle_stop'):
          prior = controller.odyssey_coast_response.drag.copy()
          CS.out.gasPressed = blocked == 'interrupted_gas'
          CS.out.brakePressed = blocked in ('interrupted_brake', 'idle_stop')
          if blocked == 'idle_stop':
            CS.out.vEgo = CS.out.aEgo = 0.
            CS.odyssey_target_gear = 0
            CS.odyssey_user_brake = .5
          step()
          step()
          self.assertEqual(controller.odyssey_coast_response.drag, prior)
          self.assertFalse(controller.odyssey_coast_response.samples)
          self.assertIsNone(controller.odyssey_coast_response.coast_start)
        control.longActive = True
        control.orientationNED = [0., -.02, 0.]
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        control.actuators.accel = -.1
        CS.out = structs.CarState(vEgo=20., aEgo=.3, canValid=True)
        CS.odyssey_car_gas = 0.
        CS.odyssey_target_gear = 7
        CS.odyssey_user_brake = .015625
        CS.odyssey_computer_braking = False
        output, messages = step()
        self.assertEqual(len(messages), 1)
        signals = parser.vl['ACC_CONTROL']
        self.assertEqual(signals['BRAKE_REQUEST'], learned)
        self.assertAlmostEqual(signals['ACCEL_COMMAND'], -.1, delta=.01)
        self.assertAlmostEqual(output.accel, -.1, delta=.01)
        if learned:
          self.assertEqual(signals['GAS_COMMAND'], -30000)
          safety = libsafety_py.libsafety
          config = CP.safetyConfigs[-1]
          self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
          safety.init_tests()
          safety.set_controls_allowed(True)
          for addr, dat, bus in messages:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))

  def test_coast_estimate_does_not_learn_changing_grade_as_drag(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    control = structs.CarControl(orientationNED=[0., 0., 0.])
    state = structs.CarState(vEgo=20., canValid=True)
    CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0., odyssey_shift_activity=119, odyssey_target_gear=7,
                         odyssey_user_brake=0., odyssey_computer_braking=False)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    drag = -.18
    for frame in range(800):
      # Passive acceleration changes with gravity while drivetrain drag stays fixed.
      pitch = 0. if frame < 200 else -.00025 * (frame - 200) if frame < 400 else -.05 + .00025 * (frame - 400)
      control.orientationNED = [0., pitch, 0.]
      state.aEgo = -ACCELERATION_DUE_TO_GRAVITY * math.sin(pitch) + drag
      state.vEgo += state.aEgo * DT_CTRL
      now = 1_000_000_000 + frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
      _, sends = controller.update(control.as_reader(), CS, now)
      messages = [msg for msg in sends if msg[0] == 0x1DF]
      if messages:
        parser.update([(now, messages)])
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
        self.assertEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], 0.)
      if frame >= 200:
        self.assertAlmostEqual(controller.odyssey_coast_response.drag[7], drag)

  def test_settled_coast_overdeceleration_enters_mapped_gas_and_retains_brake_authority(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    safety = libsafety_py.libsafety
    config = CP.safetyConfigs[-1]
    self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
    safety.init_tests()
    safety.set_controls_allowed(True)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    control = structs.CarControl()
    control.enabled = control.longActive = True
    control.orientationNED = [0.0, 0.03, 0.0]
    control.actuators.accel = -0.18
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState()
    state.vEgo, state.aEgo = 21.0, -0.45
    state.canValid = True
    CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0.0,
                         odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)

    def step():
      frame = controller.frame
      now = 1_000_000_000 + frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = now
      CS.odyssey_target_gear_ts_nanos = now
      CS.odyssey_computer_braking_ts_nanos = now
      _, sends = controller.update(control.as_reader(), CS, now)
      messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
      if messages:
        for addr, dat, src in messages:
          self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)))
        parser.update([(now, messages)])
      return parser.vl['ACC_CONTROL']

    for _ in range(60):
      signals = step()
      self.assertEqual(signals['GAS_COMMAND'], -30000)
    for frame in range(60, 130):
      signals = step()
      if frame >= 60:
        self.assertGreater(signals['GAS_COMMAND'], 0)
        self.assertEqual(signals['BRAKE_REQUEST'], 0)
        self.assertAlmostEqual(signals['ACCEL_COMMAND'], -0.18, delta=0.01)
    control.actuators.accel = -0.6
    signals = step()
    self.assertEqual(signals['GAS_COMMAND'], -30000)
    self.assertEqual(signals['BRAKE_REQUEST'], 1)
    control.actuators.accel = 0.1
    step()
    signals = step()
    self.assertGreater(signals['GAS_COMMAND'], 0)
    self.assertEqual(signals['BRAKE_REQUEST'], 0)

  def test_excess_passive_deceleration_above_stop_speed(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    safety = libsafety_py.libsafety
    config = CP.safetyConfigs[-1]
    self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
    safety.init_tests()
    safety.set_controls_allowed(True)
    cases = ((-.1, -.45, -.45, False, True),
             (-.1, -.1, -.45, False, False),
             (-.6, -.45, -.45, False, False),
             (-.1, -.45, None, False, False),
             (-.1, -.45, -.05, False, False),
             (-.1, -.45, -.45, True, False))
    for speed, econ, (request, achieved, forecast, braking, needs_gas) in product((4.9, 5., 7.5, 20., 35.1), (False, True), cases):
      with self.subTest(speed=speed, econ=econ, request=request, forecast=forecast, braking=braking, achieved=achieved):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_eco_mode = econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_pitch.x = .05
        controller.odyssey_coast_response.gear = 4
        if forecast is not None:
          controller.odyssey_coast_response.drag[4] = forecast + ACCELERATION_DUE_TO_GRAVITY * math.sin(.05)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .05, 0.])
        control.actuators.accel = request
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=speed, aEgo=achieved, canValid=True, ecoMode=econ, ecoModeValid=True)
        now = 2_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_target_gear=4, odyssey_shift_activity=68,
                             odyssey_user_brake=.125 if braking else 0., odyssey_computer_braking=braking,
                             odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                             odyssey_computer_braking_ts_nanos=now)
        output, sends = controller.update(control.as_reader(), CS, now)
        for addr, dat, bus in sends:
          if addr == 0x1DF:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        signals = parser.vl['ACC_CONTROL']
        self.assertEqual(signals['GAS_COMMAND'] >= 0, needs_gas and 5. <= speed <= 35.)
        self.assertAlmostEqual(signals['ACCEL_COMMAND'], request, delta=.01)
        self.assertAlmostEqual(output.accel, request, delta=.01)
        if needs_gas and 5. <= speed <= 35.:
          self.assertEqual(signals['BRAKE_REQUEST'], 0)
        if request == -.6 or speed < 5.:
          self.assertEqual(signals['BRAKE_REQUEST'], 1)

  def test_received_brake_signal_preserves_idle_quantization_and_timestamp(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    CS = CarState(CP)
    self.assertTrue(math.isnan(CS.odyssey_user_brake))
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    parsers = CS.get_can_parsers(CP)
    CS.update(parsers)
    for i, value in enumerate((.125, .015625, 0., -.015625)):
      now = 1_000_000_000 + i * 20_000_000
      parsers[Bus.pt].update([(now, [packer.make_can_msg('VSA_STATUS', 1,
                                                       {'USER_BRAKE': value, 'COMPUTER_BRAKING': i == 0, 'COUNTER': i})])])
      CS.update(parsers)
      self.assertEqual(CS.odyssey_user_brake, value)
      self.assertEqual(CS.odyssey_computer_braking, i == 0)
      self.assertEqual(CS.odyssey_computer_braking_ts_nanos, now)

  def test_held_brake_overdeceleration_recovers_gas_without_coast_history(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for blocked in (None, 'braking', 'gas', 'intermittent_braking', 'pending', 'stale_brake', 'stale_gear',
                    'gas_pedal', 'brake_pedal', 'invalid_CAN', 'pose', 'pressure', 'missing_pressure'):
      with self.subTest(blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_pitch.x = 0.04
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[] if blocked == 'pose' else [0., .04, 0.])
        control.actuators.accel = -0.4
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=21., aEgo=-0.8, canValid=blocked != 'invalid_CAN',
                                 gasPressed=blocked == 'gas_pedal', brakePressed=blocked == 'brake_pedal')
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=1. if blocked == 'gas' else 0., odyssey_target_gear=7, odyssey_shift_activity=119,
                             odyssey_user_brake={'pressure': .0625, 'missing_pressure': math.nan}.get(blocked, .015625))
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(220):
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = now - 5_000_000
          CS.odyssey_target_gear_ts_nanos = now - (80_000_000 if blocked == 'stale_gear' else 5_000_000)
          CS.odyssey_computer_braking_ts_nanos = now - (80_000_000 if blocked == 'stale_brake' else 5_000_000)
          CS.odyssey_computer_braking = blocked == 'braking' or (blocked == 'intermittent_braking' and frame % 40 == 0)
          if blocked == 'pending':
            controller.odyssey_brake_start_frame = frame
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          signals = parser.vl['ACC_CONTROL']
          if blocked is not None or frame < 100:
            self.assertEqual(signals['GAS_COMMAND'], -30000)
            self.assertEqual(signals['BRAKE_REQUEST'], 1)
            self.assertFalse(controller.odyssey_coast_response.drag)
          elif frame >= 150:
            self.assertGreaterEqual(signals['GAS_COMMAND'], 0)
            self.assertEqual(signals['BRAKE_REQUEST'], 0)
            self.assertAlmostEqual(signals['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
            if frame >= 180:
              self.assertGreater(signals['GAS_COMMAND'], 0)

  def test_brake_release_does_not_reselect_brakes_while_waiting_for_idle_feedback(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for tail_frames, change, early_release in ((20, None, False), (120, None, False), (20, 'gear', False),
                                                (20, 'stronger', False), (20, 'beyond_coast', False), (20, 'inactive', False),
                                                (20, None, True), (20, 'gear', True)):
      with self.subTest(tail_frames=tail_frames, change=change, early_release=early_release):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_pitch.x = 0.04
        controller.odyssey_coast_response.gear = 7
        drag = -0.8 + ACCELERATION_DUE_TO_GRAVITY * math.sin(0.04)
        controller.odyssey_coast_response.drag[7] = drag
        control = structs.CarControl()
        control.enabled = control.longActive = True
        control.orientationNED = [0., 0.04, 0.]
        control.actuators.accel = -0.4
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=22., aEgo=-0.9, canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_user_brake=0.125, odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(100, 101 + tail_frames):
          now = 2_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          released = frame == 100 + tail_frames
          CS.odyssey_computer_braking = early_release and frame < 102
          if released:
            CS.odyssey_user_brake = 0.015625
            state.aEgo = -0.8
            if change == 'gear':
              CS.odyssey_target_gear = 8
              controller.odyssey_coast_response.drag[8] = drag
            elif change in ('stronger', 'beyond_coast'):
              control.actuators.accel = -1.05 if change == 'beyond_coast' else -0.95
            elif change == 'inactive':
              control.longActive = False
          _, sends = controller.update(control.as_reader(), CS, now)
          messages = [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1]
          if not messages:
            continue
          parser.update([(now, messages)])
          values = parser.vl['ACC_CONTROL']
          self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel if control.longActive else 0., delta=.01)
          self.assertEqual(controller.odyssey_coast_response.drag[7], drag)
          if released and change is None:
            self.assertGreaterEqual(values['GAS_COMMAND'], 0)
            self.assertEqual(values['BRAKE_REQUEST'], 0)
          else:
            self.assertEqual(values['GAS_COMMAND'], -30000)
            self.assertEqual(values['BRAKE_REQUEST'], released and change == 'beyond_coast')
          if released and change == 'beyond_coast':
            self.assertEqual(controller.odyssey_brake_start_frame, frame)
        if change == 'gear':
          # The learned new-gear coast can avoid braking, but cannot bypass gas-entry settling.
          state.aEgo = -0.1
          for _ in range(2):
            now += 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
            _, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1])])
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)

  def test_coast_gas_entry_requires_settled_reliable_underresponse(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for blocked in ('settling', 'no_history', 'stale', 'pose', 'gas_pedal', 'brake_pedal', 'inactive',
                    'not_pid', 'low_speed', 'high_speed', 'gear', 'forecast', 'response',
                    'invalid_CAN', 'missing_gear', 'stale_gear', 'missing_VSA', 'stale_VSA', 'received_gas', 'received_brake'):
      with self.subTest(blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_pitch.x = 0.03
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.coast_start = 0
        controller.odyssey_coast_response.drag[7] = -0.45 + ACCELERATION_DUE_TO_GRAVITY * math.sin(0.03)
        control = structs.CarControl()
        control.enabled = control.longActive = True
        control.orientationNED = [0.0, 0.03, 0.0]
        control.actuators.accel = -0.18
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState()
        state.vEgo, state.aEgo = 21.0, -0.45
        state.canValid = True
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0.0,
                             odyssey_engine_torque_ts_nanos=1_000_000_000, odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=1_000_000_000,
                             odyssey_target_gear_ts_nanos=1_000_000_000)
        if blocked == 'settling':
          controller.odyssey_coast_response.coast_start = 98
        elif blocked == 'no_history':
          controller.odyssey_coast_response.drag.clear()
        elif blocked == 'stale':
          CS.odyssey_engine_torque_ts_nanos -= 80_000_000
        elif blocked == 'pose':
          control.orientationNED = []
        elif blocked == 'gas_pedal':
          state.gasPressed = True
        elif blocked == 'brake_pedal':
          state.brakePressed = True
        elif blocked == 'inactive':
          control.longActive = False
        elif blocked == 'not_pid':
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
        elif blocked == 'low_speed':
          state.vEgo = 4.0
        elif blocked == 'gear':
          CS.odyssey_target_gear = 8
          controller.odyssey_coast_response.drag[8] = controller.odyssey_coast_response.drag[7]
        elif blocked == 'forecast':
          controller.odyssey_coast_response.drag[7] = -0.3 + ACCELERATION_DUE_TO_GRAVITY * math.sin(0.03)
        elif blocked == 'response':
          state.aEgo = -0.1
        elif blocked == 'high_speed':
          state.vEgo = 40.0
        elif blocked == 'invalid_CAN':
          state.canValid = False
        elif blocked == 'missing_gear':
          CS.odyssey_target_gear_ts_nanos = 0
        elif blocked == 'stale_gear':
          CS.odyssey_target_gear_ts_nanos -= 80_000_000
        elif blocked == 'missing_VSA':
          CS.odyssey_computer_braking_ts_nanos = 0
        elif blocked == 'stale_VSA':
          CS.odyssey_computer_braking_ts_nanos -= 80_000_000
        elif blocked == 'received_gas':
          CS.odyssey_car_gas = 1.0
          controller.odyssey_brake_selected = True
        elif blocked == 'received_brake':
          CS.odyssey_computer_braking = True
          controller.odyssey_brake_selected = True
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        _, sends = controller.update(control.as_reader(), CS, 1_000_000_000)
        parser.update([(1_000_000_000, [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1])])
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], blocked in ('low_speed', 'received_gas'))

  def test_brake_entry_ignores_transient_passive_response_before_settling(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    controller.odyssey_pitch.x = 0.04
    controller.odyssey_coast_response.gear = 7
    controller.odyssey_coast_response.drag[7] = -0.8 + ACCELERATION_DUE_TO_GRAVITY * math.sin(0.04)
    control = structs.CarControl()
    control.enabled = control.longActive = True
    control.orientationNED = [0.0, 0.04, 0.0]
    control.actuators.accel = -0.4
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState()
    state.vEgo, state.canValid = 22.0, True
    CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0.0,
                         odyssey_shift_activity=0, odyssey_target_gear=7, odyssey_user_brake=0., odyssey_computer_braking=False)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    for frame in range(2 * ODYSSEY_RESPONSE_DELAY_FRAMES + 1):
      now = 2_000_000_000 + frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
      state.aEgo = -0.8 if 2 <= frame <= 6 or frame == 2 * ODYSSEY_RESPONSE_DELAY_FRAMES else -0.1
      _, sends = controller.update(control.as_reader(), CS, now)
      messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
      if not messages:
        continue
      parser.update([(now, messages)])
      values = parser.vl['ACC_CONTROL']
      # Ignore transients before settling and a single-frame dip after under-deceleration.
      self.assertEqual(values['GAS_COMMAND'], -30000)
      self.assertEqual(values['BRAKE_REQUEST'], 1)

    entered_frame = None
    for frame in range(2 * ODYSSEY_RESPONSE_DELAY_FRAMES + 1, 2 * ODYSSEY_RESPONSE_DELAY_FRAMES + 60):
      now = 2_000_000_000 + frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
      state.aEgo = -0.8
      _, sends = controller.update(control.as_reader(), CS, now)
      messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
      if not messages:
        continue
      parser.update([(now, messages)])
      values = parser.vl['ACC_CONTROL']
      if not values['BRAKE_REQUEST']:
        self.assertGreaterEqual(values['GAS_COMMAND'], 0)
        entered_frame = frame
        break
    self.assertIsNotNone(entered_frame)

    for offset in range(1, 7):
      frame = entered_frame + offset
      now = 2_000_000_000 + frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
      state.aEgo = -0.8 if offset >= 4 else -0.1
      control.actuators.accel = 0.1 if offset in (1, 6) else -0.4
      _, sends = controller.update(control.as_reader(), CS, now)
      messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
      if not messages:
        continue
      parser.update([(now, messages)])
      values = parser.vl['ACC_CONTROL']
      # Settled gas authority survives a brief response transient.
      self.assertEqual(values['BRAKE_REQUEST'], 0)
      self.assertGreaterEqual(values['GAS_COMMAND'], 0)

  def test_passive_gas_floor_feedback_delay_continuity_and_brake_fallback(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for change in ('none', 'at_target', 'approaching_passive', 'transient', 'excess', 'stronger'):
      with self.subTest(change=change):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        # Keep this delayed-feedback fixture at the calibrated gas floor.
        controller.odyssey_pitch.x = 0.02
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.drag[7] = -0.8 + ACCELERATION_DUE_TO_GRAVITY * math.sin(0.02)
        control = structs.CarControl()
        control.enabled = control.longActive = True
        control.orientationNED = [0.0, 0.02, 0.0]
        control.actuators.accel = -0.4
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState()
        state.vEgo, state.aEgo, state.canValid = 22.0, -0.8, True
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0.0,
                             odyssey_shift_activity=0, odyssey_target_gear=7, odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        safety = libsafety_py.libsafety
        config = CP.safetyConfigs[-1]
        self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
        safety.init_tests()
        safety.set_controls_allowed(True)
        last_gas = 0
        first_positive = None
        first_excess_brake = None
        for frame in range(100, 222):
          now = 2_000_000_000 + (frame - 100) * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = now - 10_000_000
          CS.odyssey_target_gear_ts_nanos = now - 10_000_000
          CS.odyssey_computer_braking_ts_nanos = now - 10_000_000
          if frame >= 160:
            if change == 'at_target':
              state.aEgo = -0.4
            elif change == 'approaching_passive':
              control.actuators.accel = -0.7
              state.aEgo = -0.7
            elif change == 'excess':
              state.aEgo = 0.0
            elif change == 'transient':
              state.aEgo = 0.0 if frame < 172 else -0.8
            elif change == 'stronger':
              control.actuators.accel = -0.95
          output, sends = controller.update(control.as_reader(), CS, now)
          messages = [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1]
          if not messages:
            continue
          for addr, dat, src in messages:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, src, dat)))
          parser.update([(now, messages)])
          values = parser.vl['ACC_CONTROL']
          gas, brake = values['GAS_COMMAND'], values['BRAKE_REQUEST']
          self.assertFalse(gas > -30000 and brake)
          self.assertAlmostEqual(output.accel, values['ACCEL_COMMAND'], delta=0.01)
          if frame >= 160 and change == 'excess' and brake and first_excess_brake is None:
            first_excess_brake = frame
          if frame >= 160 and (change == 'stronger' or (change == 'excess' and first_excess_brake is not None)):
            self.assertEqual(gas, -30000)
            self.assertEqual(brake, 1)
          else:
            self.assertGreaterEqual(gas, 0)
            self.assertEqual(brake, 0)
            self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel, delta=0.01)
            self.assertLessEqual(abs(gas - last_gas), ODYSSEY_RESPONSE_SLEW_COUNTS)
            self.assertLessEqual(gas, controller.params.BOSCH_GAS_LOOKUP_V[-1])
            self.assertLessEqual(controller.odyssey_gas_response.integral, ODYSSEY_RESPONSE_MAX_COUNTS)
            if frame < 152:
              self.assertEqual(gas, 0)
            if gas > 0 and first_positive is None:
              first_positive = frame
          last_gas = gas
        self.assertEqual(first_positive, 100 + 2 * (ODYSSEY_RESPONSE_DELAY_FRAMES + 1))
        if change == 'none':
          self.assertGreater(last_gas, 0)
        if change == 'excess':
          assert first_excess_brake is not None
          self.assertLessEqual(first_excess_brake, 160 + 2 * ODYSSEY_RESPONSE_DELAY_FRAMES + 2)

  def test_settled_zero_gas_yields_to_a_closer_coast_response(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, passive, reported_gas in product((False, True), (-.38, -.8), (0., 1.)):
      with self.subTest(econ=econ, passive=passive, reported_gas=reported_gas):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_eco_mode = econ
        controller.odyssey_gas_selected = True
        controller.odyssey_pitch.x = .02
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.drag[7] = passive + ACCELERATION_DUE_TO_GRAVITY * math.sin(.02)
        # Gas feedback is mature, but its issued command has only just reached zero.
        for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 1):
          controller.odyssey_gas_response.update(-.32, -.18, .02, 24., 7, True, shift_activity=119)
        CS = CarState(CP)
        CS.update(CS.get_can_parsers(CP))
        CS.out = structs.CarState(vEgo=24., aEgo=-.18, canValid=True, ecoModeValid=True, ecoMode=econ)
        CS.odyssey_target_gear, CS.odyssey_shift_activity = 7, 119
        CS.odyssey_car_gas = reported_gas
        CS.odyssey_user_brake, CS.odyssey_computer_braking = 0., False
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .02, 0.])
        control.actuators.accel = -.32
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        first_coast = None
        expected = passive == -.38 and reported_gas == 0.
        for frame in range(100, 161):
          now = 2_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          output, sends = controller.update(control.as_reader(), CS, now)
          messages = [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1]
          if not messages:
            continue
          parser.update([(now, messages)])
          gas, brake = (parser.vl['ACC_CONTROL'][key] for key in ('GAS_COMMAND', 'BRAKE_REQUEST'))
          self.assertEqual(brake, 0)
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], -.32, delta=.01)
          self.assertAlmostEqual(output.accel, -.32, delta=.01)
          if gas == -30000:
            if first_coast is None:
              first_coast = frame
            self.assertTrue(expected)
          else:
            self.assertGreaterEqual(gas, 0)
          if frame < 100 + 2 * (ODYSSEY_RESPONSE_DELAY_FRAMES + 1):
            self.assertIsNone(first_coast)
        self.assertEqual(first_coast, 100 + 2 * (ODYSSEY_RESPONSE_DELAY_FRAMES + 1) if expected else None)

  def test_gas_continuity_does_not_cycle_on_transient_response(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request, blocked in product((-.26, -.30, -.31, -.5),
                                   (None, 'latest_error', 'activity', 'stronger', 'no_history', 'forecast', 'at_forecast', 'gear',
                                    'stale_engine', 'stale_gear', 'stale_VSA', 'invalid_CAN', 'pose', 'gas_pedal',
                                    'brake_pedal', 'inactive', 'not_pid', 'low_speed', 'high_speed', 'received_brake')):
      with self.subTest(request=request, blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_gas_selected = True
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.drag[7] = -0.55
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -0.1
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=-0.1, canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

        def step(frame, CS=CS, controller=controller, control=control, parser=parser, blocked=blocked):
          now = 2_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          if frame >= 160:
            if blocked == 'stale_engine':
              CS.odyssey_engine_torque_ts_nanos -= 60_000_000
            elif blocked == 'stale_gear':
              CS.odyssey_target_gear_ts_nanos -= 60_000_000
            elif blocked == 'stale_VSA':
              CS.odyssey_computer_braking_ts_nanos -= 60_000_000
          output, sends = controller.update(control.as_reader(), CS, now)
          messages = [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1]
          parser.update([(now, messages)])
          values = parser.vl['ACC_CONTROL']
          self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel if control.longActive else 0., delta=.01)
          self.assertAlmostEqual(output.accel, values['ACCEL_COMMAND'], delta=.01)
          self.assertFalse(values['GAS_COMMAND'] > -30000 and values['BRAKE_REQUEST'])
          return values

        for frame in range(100, 160):
          step(frame)
        self.assertEqual(len(controller.odyssey_gas_response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
        control.actuators.accel, state.aEgo = request, 0.3
        if blocked in ('latest_error', 'activity'):
          controller.odyssey_gas_response.error.x = -1.
          if blocked == 'latest_error':
            state.aEgo = control.actuators.accel
          else:
            CS.odyssey_shift_activity = 1
        elif blocked == 'stronger':
          control.actuators.accel = -0.65
        elif blocked == 'no_history':
          controller.odyssey_coast_response.drag.clear()
        elif blocked == 'forecast':
          controller.odyssey_coast_response.drag[7] = -0.1
        elif blocked == 'at_forecast':
          controller.odyssey_coast_response.drag[7] = control.actuators.accel
        elif blocked == 'gear':
          CS.odyssey_target_gear = 8
        elif blocked == 'invalid_CAN':
          state.canValid = False
        elif blocked == 'pose':
          control.orientationNED = []
        elif blocked == 'gas_pedal':
          state.gasPressed = True
        elif blocked == 'brake_pedal':
          state.brakePressed = True
        elif blocked == 'inactive':
          control.longActive = False
        elif blocked == 'not_pid':
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
        elif blocked == 'low_speed':
          state.vEgo = 4.9
        elif blocked == 'high_speed':
          state.vEgo = 35.1
        elif blocked == 'received_brake':
          CS.odyssey_computer_braking = True
        for frame in range(160, 201):
          if blocked in (None, 'latest_error', 'activity') and frame == 172:
            state.aEgo = -0.6
          if blocked in (None, 'latest_error', 'activity') and frame == 200:
            control.actuators.accel, state.aEgo = -0.65, 0.3
          values = step(frame)
          if frame % 2:
            continue
          if blocked in (None, 'latest_error', 'activity') and frame < 200:
            self.assertGreaterEqual(values['GAS_COMMAND'], 0)
            self.assertEqual(values['BRAKE_REQUEST'], 0)
            if blocked != 'activity':
              self.assertEqual(len(controller.odyssey_gas_response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
            if frame <= 170:
              self.assertEqual(values['GAS_COMMAND'], 0)
            if frame == 198 and blocked is None:
              self.assertGreater(values['GAS_COMMAND'], 0)
          else:
            self.assertEqual(values['GAS_COMMAND'], -30000)
            self.assertEqual(values['BRAKE_REQUEST'], control.longActive and
                             (control.actuators.accel < ODYSSEY_ROAD_BRAKE_ENTRY or blocked == 'low_speed'))

  def test_calibrated_gas_is_not_dropped_by_a_transient_excess(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, change in product((False, True), (None, 'warmup', 'gear', 'positive_error', 'zero_error', 'excess', 'stronger', 'forecast',
                                              'offset_at_floor', 'coast_release', 'invalid_accel')):
      with self.subTest(econ=econ, change=change):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.odyssey_eco_mode = econ
        controller.odyssey_gas_selected = True
        controller.frame = 100
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .08, 0.])
        control.actuators.accel = -.1
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=0., canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=0, odyssey_target_gear=5,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

        def step(controller=controller, CS=CS, control=control, parser=parser):
          now = 2_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          return dict(parser.vl['ACC_CONTROL'])

        for _ in range(60):
          step()
        self.assertTrue(controller.odyssey_gas_response.error.initialized)
        self.assertLess(controller.odyssey_gas_response.error.x, 0.)
        self.assertFalse(controller.odyssey_coast_response.drag)
        control.actuators.accel = -.21
        if change == 'warmup':
          controller.odyssey_gas_response.clear_observer()
        elif change == 'gear':
          CS.odyssey_target_gear = 6
        elif change == 'positive_error':
          controller.odyssey_gas_response.error.x = .1
        elif change == 'zero_error':
          controller.odyssey_gas_response.error.x = 0.
        elif change == 'excess':
          controller.odyssey_gas_response.error.x = -.4
        elif change == 'stronger':
          control.actuators.accel = -.8
        elif change == 'forecast':
          controller.odyssey_coast_response.drag[5] = -.05 + ACCELERATION_DUE_TO_GRAVITY * math.sin(.08)
        elif change == 'invalid_accel':
          state.aEgo = math.nan
        elif change == 'offset_at_floor':
          control.orientationNED = [0., 0., 0.]
          controller.odyssey_gas_response.correction = controller.odyssey_gas_response.integral = 50.
        elif change == 'coast_release':
          controller.odyssey_gas_coast_release.gear = 5
          controller.odyssey_gas_coast_release.active = controller.odyssey_gas_coast_release.exhausted = True
        values = step()
        self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
        self.assertEqual(values['BRAKE_REQUEST'], change == 'stronger')
        if change is None:
          self.assertGreater(values['GAS_COMMAND'], 0)
          # Stronger deceleration still restores braking on the next command.
          control.actuators.accel = -.8
          step()
          values = step()
          self.assertEqual(values['GAS_COMMAND'], -30000)
          self.assertEqual(values['BRAKE_REQUEST'], 1)
        else:
          self.assertEqual(values['GAS_COMMAND'], -30000)

  def test_mild_request_does_not_drop_needed_gas(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for change, eco_mode in product((None, 'at_target', 'more_decel', 'excess', 'stronger', 'gear', 'activity', 'stale_engine', 'stale_gear',
                                    'stale_VSA', 'invalid_CAN', 'pose', 'gas_pedal', 'brake_pedal', 'inactive', 'not_pid',
                                    'low_speed', 'high_speed', 'no_offset', 'no_offset_at_floor', 'new_domain', 'received_brake',
                                    'pressure', 'forecast'),
                                   (False, True)):
      with self.subTest(change=change, eco_mode=eco_mode):
        controller = CarController({Bus.pt: dbc}, CP)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .08, 0.])
        control.actuators.accel = .05
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=15., aEgo=.05, canValid=True, ecoMode=eco_mode, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=0, odyssey_target_gear=4,
                             odyssey_user_brake=0., odyssey_computer_braking=False)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        safety = libsafety_py.libsafety
        config = CP.safetyConfigs[-1]
        self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
        safety.init_tests()
        safety.set_controls_allowed(True)

        for frame in range(200 if change in (None, 'at_target', 'gear', 'activity') else 142):
          now = 2_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          if frame == 60:
            control.actuators.accel, state.aEgo = -.25, -.34
          if frame == 140:
            self.assertFalse(controller.odyssey_coast_response.drag)
            self.assertGreater(controller.odyssey_gas_response.correction, 0.)
            self.assertEqual(len(controller.odyssey_gas_response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
            control.actuators.accel = -.27
            if change == 'at_target':
              state.aEgo = control.actuators.accel
            elif change == 'excess':
              state.aEgo = .1
            elif change == 'stronger':
              control.actuators.accel = -.95
            elif change == 'more_decel':
              control.actuators.accel = -.4
            elif change == 'gear':
              CS.odyssey_target_gear = 5
            elif change == 'activity':
              CS.odyssey_shift_activity = 1
            elif change == 'stale_engine':
              CS.odyssey_engine_torque_ts_nanos -= 80_000_000
            elif change == 'stale_gear':
              CS.odyssey_target_gear_ts_nanos -= 80_000_000
            elif change == 'stale_VSA':
              CS.odyssey_computer_braking_ts_nanos -= 80_000_000
            elif change == 'invalid_CAN':
              state.canValid = False
            elif change == 'pose':
              control.orientationNED = []
            elif change == 'gas_pedal':
              state.gasPressed = True
            elif change == 'brake_pedal':
              state.brakePressed = True
            elif change == 'inactive':
              control.longActive = False
            elif change == 'not_pid':
              control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
            elif change == 'low_speed':
              state.vEgo = 4.9
            elif change == 'high_speed':
              state.vEgo = 35.1
            elif change in ('no_offset', 'no_offset_at_floor'):
              controller.odyssey_gas_response.correction = 0.
              if change == 'no_offset_at_floor':
                control.orientationNED = [0., 0., 0.]
            elif change == 'new_domain':
              controller.odyssey_gas_selected = False
            elif change == 'received_brake':
              CS.odyssey_computer_braking = True
            elif change == 'pressure':
              CS.odyssey_user_brake = .03125
            elif change == 'forecast':
              controller.odyssey_coast_response.drag[4] = -.1 + ACCELERATION_DUE_TO_GRAVITY * math.sin(.08)
          output, sends = controller.update(control.as_reader(), CS, now)
          messages = [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1]
          if not messages:
            continue
          for addr, dat, bus in messages:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
          parser.update([(now, messages)])
          values = parser.vl['ACC_CONTROL']
          if frame >= 140:
            self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel if control.longActive else 0., delta=.01)
            self.assertAlmostEqual(output.accel, values['ACCEL_COMMAND'], delta=.01)
            self.assertEqual(values['BRAKE_REQUEST'], change in ('stronger', 'low_speed'))
            if change in (None, 'at_target', 'more_decel', 'gear', 'activity', 'no_offset'):
              self.assertGreater(values['GAS_COMMAND'], 0)
              if change in ('gear', 'activity'):
                # Restart delayed history while retaining gas still needed by the live response.
                self.assertEqual(controller.odyssey_gas_response.drivetrain, (CS.odyssey_target_gear, CS.odyssey_shift_activity))
                self.assertEqual(len(controller.odyssey_gas_response.requests),
                                 min((frame - 140) // 2 + 1, ODYSSEY_RESPONSE_DELAY_FRAMES + 1))
              else:
                self.assertEqual(len(controller.odyssey_gas_response.requests), ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
            else:
              self.assertEqual(values['GAS_COMMAND'], -30000)

  def test_calibrated_uphill_gas_does_not_require_a_learned_offset(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, pitch, achieved in product((False, True), (0., .08), (-.4, -.27, 0.)):
      with self.subTest(econ=econ, pitch=pitch, achieved=achieved):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_eco_mode = econ
        controller.odyssey_gas_selected = True
        controller.odyssey_pitch.x = pitch
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., pitch, 0.])
        control.actuators.accel = -.27
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=achieved, canValid=True, ecoMode=econ, ecoModeValid=True)
        now = 2_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=0, odyssey_target_gear=6,
                             odyssey_user_brake=0., odyssey_computer_braking=False,
                             odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                             odyssey_computer_braking_ts_nanos=now)
        output, sends = controller.update(control.as_reader(), CS, now)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [m for m in sends if m[0] == 0x1DF])])
        values = parser.vl['ACC_CONTROL']
        self.assertEqual(values['BRAKE_REQUEST'], 0)
        self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
        self.assertAlmostEqual(output.accel, values['ACCEL_COMMAND'], delta=.01)
        self.assertFalse(controller.odyssey_coast_response.drag)
        self.assertEqual(controller.odyssey_gas_response.correction, 0.)
        if pitch > 0. and state.aEgo <= control.actuators.accel:
          self.assertGreater(values['GAS_COMMAND'], 0)
        else:
          self.assertEqual(values['GAS_COMMAND'], -30000)

  def test_prior_coast_response_braking_cancels_gas_preactivation(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    controller.frame = 100
    controller.odyssey_coast_response.gear = 7
    controller.odyssey_coast_response.coast_start = 98
    controller.odyssey_coast_response.drag[7] = 0.3
    control = structs.CarControl()
    control.enabled = control.longActive = True
    control.orientationNED = [0.0, 0.0, 0.0]
    control.actuators.accel = -0.05
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState()
    state.vEgo, state.aEgo, state.canValid = 22.0, 0.3, True
    CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0.0,
                         odyssey_engine_torque_ts_nanos=1_990_000_000, odyssey_shift_activity=0, odyssey_target_gear=7,
                         odyssey_target_gear_ts_nanos=1_990_000_000,
                         odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=1_990_000_000)
    _, sends = controller.update(control.as_reader(), CS, 2_000_000_000)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    parser.update([(2_000_000_000, [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1])])
    self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
    self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)

  def test_settled_coast_deceleration_shortfall_enters_brakes_and_releases_above_coast(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    control = structs.CarControl()
    control.enabled = control.longActive = True
    control.orientationNED = [0.0, -0.03, 0.0]
    control.actuators.accel = -0.15
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState()
    state.vEgo, state.aEgo, state.canValid = 20.0, 0.3, True
    CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0.0,
                         odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=7,
                         odyssey_target_gear_ts_nanos=0,
                         odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)

    def step():
      now = 1_000_000_000 + controller.frame * 10_000_000
      CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
      output, sends = controller.update(control.as_reader(), CS, now)
      parser.update([(now, [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1])])
      return output, parser.vl['ACC_CONTROL']

    for _ in range(50):
      _, signals = step()
      self.assertEqual(signals['BRAKE_REQUEST'], 0)
    for _ in range(50):
      output, signals = step()
    self.assertEqual(signals['BRAKE_REQUEST'], 1)
    self.assertEqual(signals['GAS_COMMAND'], -30000)
    self.assertAlmostEqual(signals['ACCEL_COMMAND'], -0.15, delta=0.01)
    self.assertAlmostEqual(output.accel, signals['ACCEL_COMMAND'], delta=0.01)
    control.actuators.accel = 0.4
    state.aEgo = 0.0
    _, signals = step()
    self.assertEqual(signals['BRAKE_REQUEST'], 0)
    self.assertGreater(signals['GAS_COMMAND'], 0)

  def test_cold_coast_shortfall_enters_light_brake_and_retains_its_release_forecast(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    for request in (-.20, 0., .1):
      with self.subTest(request=request):
        CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
        safety = libsafety_py.libsafety
        config = CP.safetyConfigs[-1]
        self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
        safety.init_tests()
        safety.set_controls_allowed(True)
        dbc = DBC[CP.carFingerprint][Bus.pt]
        controller = CarController({Bus.pt: dbc}, CP)
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0.0, -0.03, 0.0])
        control.actuators.accel = min(request, 0.)
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20.0, aEgo=0.35, canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0.0,
                             odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_target_gear_ts_nanos=0,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(80):
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          if frame == 60:
            control.actuators.accel = request
          elif frame == 62:
            control.actuators.accel = -0.13
            state.aEgo = -0.5
            CS.odyssey_computer_braking = True
          elif frame == 74:
            control.actuators.accel = 0.1
          elif frame == 76:
            control.actuators.accel = 0.4
          elif frame == 78:
            CS.odyssey_computer_braking = False
          output, sends = controller.update(control.as_reader(), CS, now)
          if frame % 2:
            continue
          messages = [s for s in sends if s[0] == 0x1DF and s[2] == 1]
          for addr, dat, bus in messages:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
          parser.update([(now, messages)])
          signals = parser.vl['ACC_CONTROL']
          self.assertEqual(signals['BRAKE_REQUEST'], 60 <= frame < 76)
          if 60 <= frame < 76:
            self.assertEqual(signals['GAS_COMMAND'], -30000)
            self.assertAlmostEqual(signals['ACCEL_COMMAND'], control.actuators.accel, delta=0.01)
            self.assertAlmostEqual(output.accel, signals['ACCEL_COMMAND'], delta=0.01)
            self.assertIsNotNone(controller.odyssey_coast_response.drag.get(7))
          if frame == 76:
            self.assertEqual(signals['GAS_COMMAND'], -30000)
          if frame == 78:
            self.assertGreater(signals['GAS_COMMAND'], 0)

  def test_bad_coast_inputs_cannot_authorize_braking_after_reception_recovers(self):
    from opendbc.safety.tests.libsafety import libsafety_py

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    faults = ('invalid_can', 'missing_gear', 'stale_gear', 'future_gear', 'missing_brake', 'stale_brake',
              'future_brake', 'missing_gas', 'stale_gas', 'future_gas')
    for blocked, known in [(None, False)] + [(fault, known) for fault in faults for known in (False, True)]:
      with self.subTest(blocked=blocked, known=known):
        safety = libsafety_py.libsafety
        config = CP.safetyConfigs[-1]
        self.assertEqual(safety.set_safety_hooks(config.safetyModel.raw, config.safetyParam), 0)
        safety.init_tests()
        safety.set_controls_allowed(True)
        controller = CarController({Bus.pt: dbc}, CP)
        if known:
          for frame in range(0, 64, 2):
            controller.odyssey_coast_response.update(frame, 7, -0.03, 0.3, True, True)
          controller.frame = 64
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0.0, -0.03, 0.0])
        control.actuators.accel = -0.15
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20.0, aEgo=0.3, canValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0.0,
                             odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_target_gear_ts_nanos=0,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(144):
          now = 1_000_000_000 + frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
          state.canValid = True
          if blocked and frame <= 80:
            if blocked == 'invalid_can':
              state.canValid = False
            else:
              fault, signal = blocked.split('_')
              timestamp = {'missing': 0, 'stale': now - 60_000_000, 'future': now + 1}[fault]
              name = {'gear': 'odyssey_target_gear_ts_nanos', 'brake': 'odyssey_computer_braking_ts_nanos',
                      'gas': 'odyssey_engine_torque_ts_nanos'}[signal]
              setattr(CS, name, timestamp)
          _, sends = controller.update(control.as_reader(), CS, now)
          if frame % 2:
            continue
          messages = [s for s in sends if s[0] == 0x1DF and s[2] == 1]
          for addr, dat, bus in messages:
            self.assertTrue(safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)))
          parser.update([(now, messages)])
          first_brake = 60 if blocked is None else 142
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], frame >= first_brake)
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)

  def test_coast_brake_entry_requires_fresh_reliable_excess_acceleration(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for request, blocked in product((-.15, 0., .1), (None, 'short_coast', 'no_history', 'stale', 'pose', 'gas_pedal', 'brake_pedal', 'inactive',
                    'not_pid', 'low_speed', 'high_speed', 'unknown_gear', 'forecast', 'response',
                    'invalid_can', 'stale_gear', 'missing_gear', 'future_gear', 'stale_brake', 'missing_brake',
                    'future_brake', 'received_gas', 'received_brake', 'previous_gas')):
      with self.subTest(request=request, blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_pitch.x = -0.03
        controller.odyssey_coast_response.gear = 7
        controller.odyssey_coast_response.coast_start = 0
        controller.odyssey_coast_response.drag[7] = 0.5 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.03)
        control = structs.CarControl()
        control.enabled = control.longActive = True
        control.orientationNED = [0.0, -0.03, 0.0]
        control.actuators.accel = request
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState()
        state.vEgo, state.aEgo, state.canValid = 20.0, 0.5, True
        CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0.0,
                             odyssey_engine_torque_ts_nanos=1_000_000_000, odyssey_shift_activity=0, odyssey_target_gear=7,
                             odyssey_target_gear_ts_nanos=1_000_000_000,
                             odyssey_user_brake=0., odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=1_000_000_000)
        if blocked == 'short_coast':
          controller.odyssey_coast_response.coast_start = 98
        elif blocked == 'no_history':
          controller.odyssey_coast_response.drag.clear()
        elif blocked == 'stale':
          CS.odyssey_engine_torque_ts_nanos -= 80_000_000
        elif blocked == 'pose':
          control.orientationNED = []
        elif blocked == 'gas_pedal':
          state.gasPressed = True
        elif blocked == 'brake_pedal':
          state.brakePressed = True
        elif blocked == 'inactive':
          control.longActive = False
        elif blocked == 'not_pid':
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
        elif blocked == 'low_speed':
          state.vEgo = 4.0
        elif blocked == 'high_speed':
          state.vEgo = 36.0
        elif blocked == 'unknown_gear':
          CS.odyssey_target_gear = 8
        elif blocked == 'forecast':
          controller.odyssey_coast_response.drag[7] = -0.1 + ACCELERATION_DUE_TO_GRAVITY * math.sin(-0.03)
        elif blocked == 'response':
          state.aEgo = -0.1
        elif blocked == 'invalid_can':
          state.canValid = False
        elif blocked in ('stale_gear', 'missing_gear', 'future_gear'):
          CS.odyssey_target_gear_ts_nanos = {
            'stale_gear': 920_000_000, 'missing_gear': 0, 'future_gear': 1_000_000_001,
          }[blocked]
        elif blocked in ('stale_brake', 'missing_brake', 'future_brake'):
          CS.odyssey_computer_braking_ts_nanos = {
            'stale_brake': 920_000_000, 'missing_brake': 0, 'future_brake': 1_000_000_001,
          }[blocked]
        elif blocked == 'received_gas':
          CS.odyssey_car_gas = 1.0
        elif blocked == 'received_brake':
          CS.odyssey_computer_braking = True
        elif blocked == 'previous_gas':
          controller.odyssey_gas_selected = True
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        _, sends = controller.update(control.as_reader(), CS, 1_000_000_000)
        parser.update([(1_000_000_000, [(addr, dat, src) for addr, dat, src in sends if addr == 0x1DF and src == 1])])
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'],
                         blocked in (None, 'short_coast') or (blocked == 'low_speed' and request <= 0.0))
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], request if blocked != 'inactive' else 0., delta=.01)

  def test_brake_feedback_release_requires_fresh_state_and_excess_deceleration(self):
    for case in (None, 'coast', 'strong', 'stale', 'future', 'missing', 'gas', 'gear', 'ineligible',
                 'response', 'positive', 'zero', 'forecast', 'invalid_forecast'):
      with self.subTest(case=case):
        now = 1_000_000_000
        request = -.4 if case == 'strong' else .1 if case == 'positive' else 0. if case == 'zero' else -.2
        timestamp = {'stale': now - 60_000_000, 'future': now + 1, 'missing': 0}.get(case, now - 5_000_000)
        passive = {'forecast': request + .01, 'invalid_forecast': -math.inf}.get(case, request - .01)
        release = odyssey_brake_release(now, request, request - (.1 if case == 'response' else .3),
                                        case != 'coast', timestamp, 1. if case == 'gas' else 0.,
                                        0 if case == 'gear' else 6, case != 'ineligible', passive)
        self.assertEqual(release, case in (None, 'coast', 'strong'))
        if release:
          self.assertEqual(odyssey_command_domains(request, 20., previous_brake=True, release_brake=release), (False, False))
          self.assertEqual(odyssey_command_domains(request, 4., previous_brake=True, release_brake=release), (False, True))

  def test_brake_release_retains_coast_until_request_or_response_needs_braking(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    controller.frame = 100
    controller.odyssey_brake_selected = True
    controller.odyssey_brake_start_frame = 0
    controller.odyssey_pitch.x = .04
    controller.odyssey_coast_response.gear = 7
    drag = -.5 + ACCELERATION_DUE_TO_GRAVITY * math.sin(.04)
    controller.odyssey_coast_response.drag[7] = drag
    control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., .04, 0.])
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState(vEgo=22., canValid=True)
    CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0., odyssey_shift_activity=0, odyssey_target_gear=7,
                         odyssey_user_brake=.125, odyssey_computer_braking=True)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    # Brake/coast hysteresis uses the existing response margin; numeric requests remain intact.
    for request, actual, received_brake, expected_brake in [(-.4, -.5, True, True),
                                                           (-.4, -.7, True, False),
                                                           (-.4, -.4, True, False),
                                                           (-.4, -.4, False, False),
                                                           (-.4, -.21, False, False),
                                                           (-.4, -.19, False, True),
                                                           (-.4, -.7, True, False),
                                                           (-.6, -.6, False, True),
                                                           (0., -.4, True, False)]:
      control.actuators.accel = request
      state.aEgo = actual
      CS.odyssey_computer_braking = received_brake
      for _ in range(2):
        now = 2_000_000_000 + controller.frame * 10_000_000
        CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
        output, sends = controller.update(control.as_reader(), CS, now)
        parser.update([(now, [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1])])
      values = parser.vl['ACC_CONTROL']
      self.assertEqual(values['BRAKE_REQUEST'], expected_brake)
      self.assertEqual(values['GAS_COMMAND'], -30000)
      self.assertAlmostEqual(values['ACCEL_COMMAND'], request, delta=.01)
      self.assertAlmostEqual(output.accel, request, delta=.00001)
      self.assertEqual(controller.odyssey_coast_response.drag[7], drag)

  def test_brake_release_does_not_reverse_on_a_small_forecast_shortfall_while_overbraking(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ in (False, True):
      with self.subTest(econ=econ):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_eco_mode = econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_pitch.x = .02
        controller.odyssey_coast_response.gear = 6
        drag = -.36 + ACCELERATION_DUE_TO_GRAVITY * math.sin(.02)
        controller.odyssey_coast_response.drag[6] = drag
        control = structs.CarControl(enabled=True, longActive=True)
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=15., canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=.25, odyssey_computer_braking=True)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for request, actual, forecast, braking in [(-.35, -.70, -.36, False),
                                                    (-.35, -.68, -.34, False),
                                                    (-.45, -.45, -.34, False),
                                                    (-.35, -.70, -.36, False),
                                                    (-.35, -.34, -.34, False),
                                                    (-.35, -.70, -.36, False),
                                                    (-.35, -.70, -.10, True),
                                                    (-.35, -.70, -.34, True)]:
          control.actuators.accel, state.aEgo = request, actual
          control.orientationNED = [0., math.asin((drag - forecast) / ACCELERATION_DUE_TO_GRAVITY), 0.]
          for _ in range(2):
            now = 1_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
            output, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          values = parser.vl['ACC_CONTROL']
          self.assertEqual(values['BRAKE_REQUEST'], braking)
          self.assertEqual(values['GAS_COMMAND'], -30000)
          self.assertAlmostEqual(values['ACCEL_COMMAND'], request, delta=.01)
          self.assertAlmostEqual(output.accel, request, delta=.00001)
          self.assertEqual(controller.odyssey_coast_response.drag[6], drag)

  def test_brake_handoff_respects_encoded_request_changes(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    cases = [(-.4575, -.4582, -.466, False), (-.34571, -.34584, -.356, False),
             (-.4549, -.4551, -.466, True), (-.3749, -.375, -.386, False)]
    for econ, (initial, next_request, stronger, changed_count) in product((False, True), cases):
      with self.subTest(econ=econ, initial=initial, next_request=next_request):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.accel = initial
        controller.odyssey_eco_mode = econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_brake_response_error.x = .3
        controller.odyssey_coast_response.gear = 6
        controller.odyssey_coast_response.drag[6] = initial + .08
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=initial - .35, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=.25, odyssey_computer_braking=True)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        commands = []
        for request, braking in [(initial, False), (next_request, False), (stronger, False), (initial - .13, True)]:
          control.actuators.accel = request
          for _ in range(2):
            now = 1_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
            output, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          values = parser.vl['ACC_CONTROL']
          commands.append(values['ACCEL_COMMAND'])
          self.assertEqual(values['BRAKE_REQUEST'], braking)
          self.assertEqual(values['GAS_COMMAND'], -30000)
          self.assertAlmostEqual(output.accel, control.actuators.accel, delta=1e-6)
        self.assertEqual(commands[1] < commands[0], changed_count)
        self.assertLess(commands[2], commands[1])

  def test_settled_excess_braking_can_release_to_a_close_coast_forecast(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ in (False, True):
      with self.subTest(econ=econ):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.accel = -.2
        controller.odyssey_eco_mode = econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_coast_response.gear = 6
        controller.odyssey_coast_response.drag[6] = -.15
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -.2
        controller.accel = control.actuators.accel
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=20., aEgo=-.55, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=.25, odyssey_computer_braking=True)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        released = False
        for _ in range(50):
          now = 1_000_000_000 + controller.frame * 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          output, sends = controller.update(control.as_reader(), CS, now)
          if not any(msg[0] == 0x1DF for msg in sends):
            continue
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          values = parser.vl['ACC_CONTROL']
          if not released:
            self.assertEqual(values['BRAKE_REQUEST'], controller.odyssey_brake_response_error.x <= .2)
          released |= not values['BRAKE_REQUEST']
          self.assertEqual(values['GAS_COMMAND'], -30000)
          self.assertAlmostEqual(values['ACCEL_COMMAND'], -.2, delta=.01)
          self.assertAlmostEqual(output.accel, -.2, delta=1e-5)
        self.assertTrue(released)
        self.assertEqual(controller.odyssey_coast_response.drag[6], -.15)
        for request, braking in [(-.35, False), (-.36, True)]:
          control.actuators.accel = request
          for _ in range(2):
            now = 2_000_000_000 + controller.frame * 10_000_000
            CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
            _, sends = controller.update(control.as_reader(), CS, now)
            parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], braking)
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], request, delta=.01)

  def test_initial_coast_margin_requires_settled_consistent_excess(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, blocked in product((False, True), (None, 'cold', 'unsettled', 'gear_change', 'stronger', 'mode_switch',
                                               'response', 'forecast', 'invalid_can', 'low_speed', 'high_speed')):
      with self.subTest(econ=econ, blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.accel = -.1 if blocked == 'stronger' else -.2
        controller.odyssey_eco_mode = not econ if blocked == 'mode_switch' else econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 80 if blocked == 'unsettled' else 0
        controller.odyssey_brake_response_error.x = 0. if blocked == 'cold' else .3
        controller.odyssey_coast_response.gear = 5 if blocked == 'gear_change' else 6
        controller.odyssey_coast_response.drag[6] = .01 if blocked == 'forecast' else -.15
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -.2
        if blocked != 'stronger':
          controller.accel = control.actuators.accel
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=4.9 if blocked == 'low_speed' else 35.1 if blocked == 'high_speed' else 20.,
                                 aEgo=-.35 if blocked == 'response' else -.55, canValid=blocked != 'invalid_can',
                                 ecoMode=econ, ecoModeValid=True)
        now = 2_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=.25, odyssey_computer_braking=True,
                             odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                             odyssey_computer_braking_ts_nanos=now)
        _, sends = controller.update(control.as_reader(), CS, now)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], blocked is not None)
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], -.2, delta=.01)

  def test_forecast_tolerance_requires_a_settled_same_gear_brake_handoff(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for start, previous_gear, expected_brake in [(None, 6, True), (80, 6, True), (0, 5, True), (0, 6, False)]:
      with self.subTest(start=start, previous_gear=previous_gear):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.accel = -.35
        controller.odyssey_brake_start_frame = start
        controller.odyssey_coast_response.gear = previous_gear
        controller.odyssey_coast_response.drag[6] = -.34
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -.35
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=15., aEgo=-.65, canValid=True)
        now = 2_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=.25, odyssey_computer_braking=True,
                             odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                             odyssey_computer_braking_ts_nanos=now)
        _, sends = controller.update(control.as_reader(), CS, now)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], expected_brake)
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], -.35, delta=.01)

  def test_initial_forecast_margin_requires_a_qualified_handoff(self):
    for context, forecast in product((False, True), (-.34, -.26, -.24, -.16)):
      with self.subTest(context=context, forecast=forecast):
        self.assertEqual(odyssey_brake_release(1_000_000_000, -.35, -.7, True, 995_000_000,
                                               0., 6, True, forecast, context), context and forecast <= -.25)
    # After initial release, full response-margin hysteresis holds coast through forecast drift.
    self.assertTrue(odyssey_brake_release(1_000_000_000, -.35, -.7, False, 995_000_000, 0., 6, True, -.24, True))
    self.assertTrue(odyssey_brake_release(1_000_000_000, -.35, -.7, False, 995_000_000, 0., 6, True, -.16, True))

  def test_settled_brake_release_does_not_chatter_when_forecast_drifts_on_next_cycle(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ in (False, True):
      with self.subTest(econ=econ):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.accel = -.35
        controller.odyssey_eco_mode = econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_brake_response_error.x = .3
        controller.odyssey_coast_response.gear = 6
        controller.odyssey_coast_response.drag[6] = -.26
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for step, pitch in enumerate((0., -.005)):
          now = 2_000_000_000 + step * 20_000_000
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., pitch, 0.])
          control.actuators.accel = -.35
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          state = structs.CarState(vEgo=15., aEgo=-.65, canValid=True, ecoMode=econ, ecoModeValid=True)
          CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                               odyssey_user_brake=.25, odyssey_computer_braking=True,
                               odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                               odyssey_computer_braking_ts_nanos=now)
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          controller.frame += 1  # Advance 50 Hz longitudinal cycle without interleaved steering-only frame.

  def test_settled_coast_rebound_filter_holds_through_transient_rebound_and_reenters_on_sustained_shortfall(self):
    for previous_brake, coast_from_brake, filtered_overdecel in product((False, True), repeat=3):
      for forecast in (-.34, -.16, -.14):
        with self.subTest(previous_brake=previous_brake, coast_from_brake=coast_from_brake,
                          filtered_overdecel=filtered_overdecel, forecast=forecast):
          expected = (not previous_brake and coast_from_brake and filtered_overdecel and forecast <= -.15)
          self.assertEqual(odyssey_brake_release(1_000_000_000, -.35, -.05, previous_brake, 995_000_000,
                                                 0., 6, True, forecast, coast_from_brake, filtered_overdecel), expected)

    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]

    def make_released_controller(econ):
      controller = CarController({Bus.pt: dbc}, CP)
      controller.frame = 100
      controller.accel = -.35
      controller.odyssey_eco_mode = econ
      controller.odyssey_brake_selected = True
      controller.odyssey_brake_start_frame = 0
      controller.odyssey_brake_response_error.x = .25
      controller.odyssey_coast_response.gear = 6
      controller.odyssey_coast_response.drag[6] = -.35
      controller.odyssey_coast_response.drag[5] = -.35
      now = 2_000_000_000
      control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
      control.actuators.accel = -.35
      control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
      state = structs.CarState(vEgo=15., aEgo=-.65, canValid=True, ecoMode=econ, ecoModeValid=True)
      CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                           odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                           odyssey_user_brake=.25, odyssey_computer_braking=True,
                           odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                           odyssey_computer_braking_ts_nanos=now)
      _, sends = controller.update(control.as_reader(), CS, now)
      parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
      parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
      self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
      self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
      self.assertGreater(controller.odyssey_brake_response_error.x, 0.0)
      controller.frame += 1
      return controller, parser

    for econ in (False, True):
      with self.subTest(econ=econ, phase='rebound_then_shortfall'):
        controller, parser = make_released_controller(econ)
        reentered_step = None
        for step in range(1, 50):
          now = 2_000_000_000 + step * 20_000_000
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
          control.actuators.accel = -.35
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          state = structs.CarState(vEgo=15., aEgo=-.05, canValid=True, ecoMode=econ, ecoModeValid=True)
          CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                               odyssey_user_brake=0., odyssey_computer_braking=False,
                               odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                               odyssey_computer_braking_ts_nanos=now)
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
          self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], -.35, delta=.01)
          if step == 1:
            self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)
          if parser.vl['ACC_CONTROL']['BRAKE_REQUEST'] == 1:
            self.assertLessEqual(controller.odyssey_brake_response_error.x, 0.0)
            reentered_step = step
            break
          self.assertGreater(controller.odyssey_brake_response_error.x, 0.0)
          controller.frame += 1
        self.assertIsNotNone(reentered_step)

      for escape in ('stronger_request', 'gear_change', 'mode_change', 'invalid_can', 'stale_can', 'brake_pedal', 'gas_pedal'):
        with self.subTest(econ=econ, escape=escape):
          controller, parser = make_released_controller(econ)
          now = 2_020_000_000
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
          control.actuators.accel = -.70 if escape == 'stronger_request' else -.35
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          state = structs.CarState(vEgo=15., aEgo=-.05,
                                   canValid=escape != 'invalid_can',
                                   brakePressed=escape == 'brake_pedal',
                                   gasPressed=escape == 'gas_pedal',
                                   ecoMode=not econ if escape == 'mode_change' else econ,
                                   ecoModeValid=True)
          CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=0., odyssey_shift_activity=102,
                               odyssey_target_gear=5 if escape == 'gear_change' else 6,
                               odyssey_user_brake=0., odyssey_computer_braking=False,
                               odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                               odyssey_computer_braking_ts_nanos=now - 60_000_000 if escape == 'stale_can' else now)
          _, sends = controller.update(control.as_reader(), CS, now)
          parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
          self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)
          self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
          if escape in ('mode_change', 'invalid_can', 'stale_can', 'brake_pedal', 'gas_pedal'):
            self.assertEqual(controller.odyssey_brake_response_error.x, 0.0)
          elif escape == 'gear_change':
            self.assertLessEqual(controller.odyssey_brake_response_error.x, 0.0)

  def test_forecast_tolerance_preserves_needed_braking(self):
    for forecast, actual, released in [(-.34, -.65, True), (-.15, -.65, True), (-.14, -.65, False),
                                        (-.34, -.34, True), (-.34, -.35, True), (-.55, -.12, False)]:
      with self.subTest(forecast=forecast, actual=actual):
        self.assertEqual(odyssey_brake_release(1_000_000_000, -.35, actual, False, 995_000_000,
                                               0., 6, True, forecast, True), released)

  def test_settled_coast_keeps_tolerance_across_requested_acceleration(self):
    for request, forecast, actual in [(-.3, -.28, -.2), (-.37, -.22, -.35)]:
      for previous_brake, handoff in product((False, True), repeat=2):
        with self.subTest(request=request, previous_brake=previous_brake, handoff=handoff):
          self.assertEqual(odyssey_brake_release(1_000_000_000, request, actual, previous_brake, 995_000_000,
                                                 0., 7, True, forecast, handoff), handoff and not previous_brake)

  def test_settled_coast_does_not_reapply_brakes_for_small_tracking_error(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, previous_request, blocked in product((False, True), (-.3, -.32),
                                                  (None, 'unsettled', 'gear', 'shortfall', 'forecast',
                                                   'invalid_can', 'stale', 'brake_pedal', 'mode_change', 'low_speed')):
      with self.subTest(econ=econ, previous_request=previous_request, blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.accel = previous_request
        controller.odyssey_eco_mode = not econ if blocked == 'mode_change' else econ
        controller.odyssey_brake_start_frame = 80 if blocked == 'unsettled' else 0
        controller.odyssey_coast_response.gear = 6 if blocked == 'gear' else 7
        controller.odyssey_coast_response.drag[7] = -.1 if blocked == 'forecast' else -.28
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -.31
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=4.9 if blocked == 'low_speed' else 20., aEgo=-.1 if blocked == 'shortfall' else -.2,
                                 canValid=blocked != 'invalid_can', brakePressed=blocked == 'brake_pedal',
                                 ecoMode=econ, ecoModeValid=True)
        now = 2_000_000_000
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=119, odyssey_target_gear=7,
                             odyssey_user_brake=0., odyssey_computer_braking=False,
                             odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                             odyssey_computer_braking_ts_nanos=now - 60_000_000 if blocked == 'stale' else now)
        output, sends = controller.update(control.as_reader(), CS, now)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], blocked is not None)
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], -.31, delta=.01)
        self.assertAlmostEqual(output.accel, -.31, delta=1e-5)

  def test_brake_release_recognizes_feedback_when_computer_braking_is_idle(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for blocked in (None, 'one_step', 'zero', 'negative', 'nan', 'infinite', 'computer_only',
                    'stale', 'future', 'invalid_can', 'unlearned', 'weak_coast', 'response', 'low_speed', 'brake_pedal'):
      with self.subTest(blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 100
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_coast_response.gear = 7
        if blocked != 'unlearned':
          controller.odyssey_coast_response.drag[7] = -.15 if blocked == 'weak_coast' else -.25
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -.2
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=4.9 if blocked == 'low_speed' else 20.,
                                 aEgo=-.3 if blocked == 'response' else -.45,
                                 canValid=blocked != 'invalid_can', brakePressed=blocked == 'brake_pedal')
        now = 2_000_000_000
        pressure = {'one_step': .015625, 'zero': 0., 'negative': -.125, 'nan': math.nan,
                    'infinite': math.inf, 'computer_only': math.nan}.get(blocked, .0625)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=119, odyssey_target_gear=7,
                             odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                             odyssey_computer_braking=blocked == 'computer_only', odyssey_user_brake=pressure,
                             odyssey_computer_braking_ts_nanos={'stale': now - 60_000_000, 'future': now + 1}.get(blocked, now))
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        output, sends = controller.update(control.as_reader(), CS, now)
        parser.update([(now, [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x1DF and bus == 1])])
        values = parser.vl['ACC_CONTROL']
        self.assertEqual(values['BRAKE_REQUEST'], blocked not in (None, 'computer_only'))
        self.assertEqual(values['GAS_COMMAND'], -30000)
        self.assertAlmostEqual(values['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
        self.assertAlmostEqual(output.accel, control.actuators.accel, delta=.00001)

  def test_brake_release_requires_coast_to_supply_requested_deceleration(self):
    for coast_error in (None, -.01, 0., .001, .1, .19):
      with self.subTest(coast_error=coast_error):
        request = -.2
        passive_accel = None if coast_error is None else request + coast_error
        release = odyssey_brake_release(1_000_000_000, request, request - .3, True, 995_000_000,
                                        0., 6, True, passive_accel)
        self.assertEqual(release, coast_error is not None and coast_error <= 0.)

  def test_brake_release_uses_received_braking_with_flat_engine_torque(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    packer = CANPacker(dbc)
    for blocked in (None, 'no_brake', 'stale_brake', 'stale_gas', 'invalid_can', 'gas_pedal',
                    'brake_pedal', 'stopping', 'low_speed', 'strong', 'strong_coast', 'coast_shortfall', 'coast_weak',
                    'coast_sufficient', 'stale_gear', 'missing_gear', 'future_gear', 'invalid_pose'):
      with self.subTest(blocked=blocked):
        controller = CarController({Bus.pt: dbc}, CP)
        CS = CarState(CP)
        parsers = CS.get_can_parsers(CP)
        CS.update(parsers)
        CS.out = structs.CarState(vEgo=4.9 if blocked == 'low_speed' else 20., canValid=blocked != 'invalid_can',
                                  gasPressed=blocked == 'gas_pedal', brakePressed=blocked == 'brake_pedal')
        control = structs.CarControl(longActive=True, enabled=True)
        forecast_case = blocked in ('strong_coast', 'coast_shortfall', 'coast_weak', 'coast_sufficient', 'stale_gear', 'missing_gear',
                                   'future_gear', 'invalid_pose')
        if forecast_case:
          control.orientationNED = [] if blocked == 'invalid_pose' else [0., -.04, 0.]
          controller.odyssey_pitch.x = -.04
          controller.odyssey_coast_response.gear = 6
          passive_accel = {'strong_coast': -.5, 'coast_sufficient': -.5, 'coast_weak': 0.}.get(blocked, .3)
          controller.odyssey_coast_response.drag[6] = passive_accel + ACCELERATION_DUE_TO_GRAVITY * math.sin(-.04)
        control.actuators.longControlState = (structs.CarControl.Actuators.LongControlState.stopping if blocked == 'stopping'
                                              else structs.CarControl.Actuators.LongControlState.pid)
        output_parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        for frame in range(24):
          now = 1_000_000_000 + frame * 10_000_000
          signals = [('VSA_STATUS', {'COMPUTER_BRAKING': blocked != 'no_brake'}),
                     ('GAS_PEDAL_2', {'ENGINE_TORQUE_ESTIMATE': -120, 'CAR_GAS': 0}),
                     ('GEARBOX_AUTO', {'TRANS_TARGET_GEAR': 6})]
          for name, values in signals:
            if frame > 0 and ((blocked == 'stale_brake' and name == 'VSA_STATUS') or
                              (blocked == 'stale_gas' and name == 'GAS_PEDAL_2') or
                              (blocked == 'stale_gear' and name == 'GEARBOX_AUTO')):
              continue
            parsers[Bus.pt].update([(now - 5_000_000, [packer.make_can_msg(name, 1, values)])])
          CS.update(parsers)
          if blocked in ('missing_gear', 'future_gear'):
            CS.odyssey_target_gear_ts_nanos = 0 if blocked == 'missing_gear' else now + 1
          control.actuators.accel = -.4 if blocked in ('strong', 'strong_coast') else -.28 + frame * .004
          CS.out.aEgo = control.actuators.accel - .3
          if frame == 0:
            controller.odyssey_brake_selected = True
          _, sends = controller.update(control.as_reader(), CS, now)
          output_parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
        retain_brake = blocked not in ('coast_sufficient', 'strong_coast')
        self.assertEqual(output_parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], retain_brake)
        self.assertEqual(output_parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)
        if blocked is None:
          self.assertAlmostEqual(output_parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], control.actuators.accel, delta=.01)
        if blocked in ('coast_shortfall', 'coast_weak'):
          for request in (0., .1, .4):
            control.actuators.accel = request
            for _ in range(2):
              now += 10_000_000
              CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now - 5_000_000
              _, sends = controller.update(control.as_reader(), CS, now)
              output_parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
            self.assertEqual(output_parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], blocked == 'coast_shortfall' and request < .3)

  def test_grade_calibration_cannot_expand_unqualified_raw_gas_continuity(self):
    gas_accel = odyssey_grade_gas_accel(-0.23, 0.03)
    self.assertEqual(odyssey_command_domains(-0.23, 20.0, previous_gas=True, gas_accel=gas_accel), (False, False))
    self.assertEqual(odyssey_command_domains(-0.23, 20.0, gas_accel=gas_accel), (False, False))
    self.assertEqual(odyssey_command_domains(-0.23, 20.0, previous_gas=True, gas_accel=-0.23), (False, False))
    self.assertEqual(odyssey_command_domains(-0.23, 20.0, previous_gas=True,
                                              gas_accel=odyssey_grade_gas_accel(-0.23, 0.01)), (False, False))
    self.assertEqual(odyssey_command_domains(-0.23, 20.0, previous_gas=True,
                                              gas_accel=odyssey_grade_gas_accel(-0.23, 0.07)), (False, False))
    self.assertEqual(odyssey_command_domains(-0.19, 20.0, previous_gas=True, gas_accel=-0.10), (True, False))
    self.assertEqual(odyssey_command_domains(-0.19, 20.0, previous_gas=True, gas_accel=-0.23), (False, False))

  def test_road_brake_wire_preserves_request_across_grade_and_response(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for pitch in (-.08, -.03, 0., .03, .08, None, math.nan):
      for actual in (-2., 2.):
        with self.subTest(pitch=pitch, actual=actual):
          controller = CarController({Bus.pt: dbc}, CP)
          CS = CarState(CP)
          CS.update(CS.get_can_parsers(CP))
          CS.out = structs.CarState(vEgo=20., aEgo=actual, canValid=True)
          control = structs.CarControl(enabled=True, longActive=True,
                                       orientationNED=[] if pitch is None else [0., pitch, 0.])
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
          for request in (-4., -.5, -.15, -.05, -.001, 0., .1, 3.):
            control.actuators.accel = request
            for _ in range(4):
              now = 1_000_000_000 + controller.frame * 10_000_000
              output, sends = controller.update(control.as_reader(), CS, now)
              parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
            expected = min(max(request, CarControllerParams.BOSCH_ACCEL_MIN), CarControllerParams.BOSCH_ACCEL_MAX)
            self.assertAlmostEqual(parser.vl['ACC_CONTROL']['ACCEL_COMMAND'], expected, delta=.01)
            self.assertAlmostEqual(output.accel, expected, delta=.00001)
            self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], request < 0.)
            if request < 0.:
              self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)

  def test_standard_and_econ_share_stock_gas_feedforward(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for speed in (3.0, 14.0, 25.0):
      for request in (0.05, 0.50, 1.10):
        results = {}
        for econ in (False, True):
          controller = CarController({Bus.pt: dbc}, CP)
          state = structs.CarState(vEgo=speed, aEgo=request, canValid=True, ecoModeValid=True, ecoMode=econ)
          CS = SimpleNamespace(out=state, v_cruise_factor=0.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                               odyssey_car_gas=0., odyssey_engine_torque_ts_nanos=0, odyssey_shift_activity=119,
                               odyssey_target_gear=7, odyssey_target_gear_ts_nanos=0, odyssey_user_brake=0.,
                               odyssey_computer_braking=False, odyssey_computer_braking_ts_nanos=0)
          control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
          control.actuators.accel = request
          control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
          output, sends = controller.update(control.as_reader(), CS, 1_000_000_000)
          parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
          parser.update([(1_000_000_000, [m for m in sends if m[0] == 0x1DF])])
          results[econ] = (output.gas, parser.vl['ACC_CONTROL']['GAS_COMMAND'])
        expected = 1600. * (request + 0.2) / 2.2
        self.assertAlmostEqual(results[False][0], expected, delta=1e-4)
        self.assertEqual(results[False][1], results[True][1])

  def test_gas_response_does_not_reramp_added_gas_while_excess_persists(self):
    response = OdysseyGasResponse()
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES * 2):
      response.update(.1, 0., .04, 20., 7, True, limits=(-100., 100.))
    self.assertGreater(response.integral, 0.)
    self.assertGreater(response.correction, 0.)
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES // 2):
      response.update(-.6, -.35, .04, 20., 7, True, limits=(0., 100.))
    self.assertEqual(response.correction, 0.)
    self.assertGreater(response.integral, 0.)
    for _ in range(10):
      self.assertEqual(response.update(-.6, -.42, .04, 20., 7, True, limits=(0., 100.)), 0.)
    previous = response.correction
    resumed = response.update(-.6, -.70, .04, 20., 7, True, limits=(0., 100.))
    self.assertGreater(resumed, 0.)
    self.assertLessEqual(abs(resumed - previous), ODYSSEY_RESPONSE_SLEW_COUNTS)

  def test_brake_settling_resets_on_gear_change_while_waiting_for_brake_release(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    controller = CarController({Bus.pt: dbc}, CP)
    controller.frame = 100
    controller.odyssey_brake_selected = True
    controller.odyssey_brake_start_frame = 0
    controller.odyssey_coast_response.gear = 7
    controller.odyssey_coast_response.drag[6] = -.34
    control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
    control.actuators.accel = .2
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    state = structs.CarState(vEgo=15., aEgo=-.65, canValid=True)
    now = 2_000_000_000
    CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                         odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                         odyssey_user_brake=.25, odyssey_computer_braking=True,
                         odyssey_engine_torque_ts_nanos=now, odyssey_target_gear_ts_nanos=now,
                         odyssey_computer_braking_ts_nanos=now)
    controller.update(control.as_reader(), CS, now)
    self.assertIsNone(controller.odyssey_brake_start_frame)

    controller.frame = 102
    now += 20_000_000
    control.actuators.accel = -.35
    CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
    _, sends = controller.update(control.as_reader(), CS, now)
    parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
    parser.update([(now, [msg for msg in sends if msg[0] == 0x1DF])])
    self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)
    self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)

  def test_coast_drag_rejects_short_rough_road_burst_on_established_estimate(self):
    response = OdysseyCoastResponse()
    for frame in range(0, 60, 2):
      response.update(frame, 6, 0.0, -0.15, True, True)
    self.assertAlmostEqual(response.drag[6], -0.15)
    # Four 100 ms burst samples leave an established estimate unchanged across a nine-sample median.
    for frame in range(60, 92, 2):
      response.update(frame, 6, 0.0, -0.50, True, True)
    self.assertAlmostEqual(response.drag[6], -0.15)
    for frame in range(92, 142, 2):
      response.update(frame, 6, 0.0, -0.15, True, True)
    self.assertAlmostEqual(response.drag[6], -0.15)

    # A sustained shift across five of nine 100 ms samples updates the established median cleanly.
    response = OdysseyCoastResponse()
    for frame in range(0, 60, 2):
      response.update(frame, 6, 0.0, -0.15, True, True)
    for frame in range(60, 142, 2):
      response.update(frame, 6, 0.0, -0.25 if frame < 102 else -0.15, True, True)
    self.assertAlmostEqual(response.drag[6], -0.25)

  def test_brake_exit_rejects_single_frame_overdecel_spike_while_filtered_error_is_underdecelerating(self):
    CP = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
    dbc = DBC[CP.carFingerprint][Bus.pt]
    for econ, computer_braking in product((False, True), (True, False)):
      with self.subTest(econ=econ, computer_braking=computer_braking):
        controller = CarController({Bus.pt: dbc}, CP)
        controller.frame = 0
        controller.odyssey_eco_mode = econ
        controller.odyssey_brake_selected = True
        controller.odyssey_brake_start_frame = 0
        controller.odyssey_coast_response.gear = 6
        controller.odyssey_coast_response.drag[6] = -0.60 if not computer_braking else -0.35
        control = structs.CarControl(enabled=True, longActive=True, orientationNED=[0., 0., 0.])
        control.actuators.accel = -0.28
        control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
        state = structs.CarState(vEgo=15., aEgo=-0.10, canValid=True, ecoMode=econ, ecoModeValid=True)
        CS = SimpleNamespace(out=state, v_cruise_factor=.44704, is_metric=False, acc_hud={}, lkas_hud={}, stock_brake={},
                             odyssey_car_gas=0., odyssey_shift_activity=102, odyssey_target_gear=6,
                             odyssey_user_brake=0.2 if computer_braking else 0.0,
                             odyssey_computer_braking=computer_braking)
        parser = CANParser(dbc, [('ACC_CONTROL', 0)], 1)
        # Settle braking with sustained under-deceleration (filtered brake error < 0).
        now = 1_000_000_000
        for _ in range(120):
          now += 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          messages = [msg for msg in sends if msg[0] == 0x1DF]
          if messages:
            parser.update([(now, messages)])
            self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)
        self.assertLess(controller.odyssey_brake_response_error.x, 0.0)

        # A single 50 Hz wheel-speed dip below the response threshold must not exit braking.
        state.aEgo = -0.58
        for _ in range(2):
          now += 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          messages = [msg for msg in sends if msg[0] == 0x1DF]
          if messages:
            parser.update([(now, messages)])
        self.assertLess(controller.odyssey_brake_response_error.x, 0.0)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 1)
        self.assertEqual(parser.vl['ACC_CONTROL']['GAS_COMMAND'], -30000)

        # Sustained over-deceleration brings the filtered error above zero and exits cleanly.
        for _ in range(60):
          now += 10_000_000
          CS.odyssey_engine_torque_ts_nanos = CS.odyssey_target_gear_ts_nanos = CS.odyssey_computer_braking_ts_nanos = now
          _, sends = controller.update(control.as_reader(), CS, now)
          messages = [msg for msg in sends if msg[0] == 0x1DF]
          if messages:
            parser.update([(now, messages)])
            if not parser.vl['ACC_CONTROL']['BRAKE_REQUEST']:
              break
        self.assertGreater(controller.odyssey_brake_response_error.x, 0.0)
        self.assertEqual(parser.vl['ACC_CONTROL']['BRAKE_REQUEST'], 0)

  def test_gas_response_reaches_exact_rails_under_discrete_steps(self):
    # Ensure discrete integral steps clamp cleanly to the usable boundary instead of stopping 1 count short.
    lower_response = OdysseyGasResponse()
    lower_ff = 100.0
    lower_limits = (-lower_ff, 1600.0 - lower_ff)
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 40):
      correction = lower_response.update(0.05, 0.40, 0.0, 15.0, 6, True, limits=lower_limits)
    self.assertAlmostEqual(lower_ff + correction, 0.0)
    expected_lower_integral = lower_limits[0] - ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * (0.05 - 0.40)
    self.assertAlmostEqual(lower_response.integral, expected_lower_integral)

    upper_response = OdysseyGasResponse()
    upper_ff = 1500.0
    upper_limits = (-upper_ff, 1600.0 - upper_ff)
    for _ in range(ODYSSEY_RESPONSE_DELAY_FRAMES + 40):
      correction = upper_response.update(0.40, 0.05, 0.0, 15.0, 6, True, limits=upper_limits)
    self.assertAlmostEqual(upper_ff + correction, 1600.0)
    expected_upper_integral = upper_limits[1] - ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * (0.40 - 0.05)
    self.assertAlmostEqual(upper_response.integral, expected_upper_integral)
