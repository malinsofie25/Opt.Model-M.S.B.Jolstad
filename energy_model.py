"""
Quasi-static energy consumption model of a battery-electric bus.

Each road segment is evaluated at constant speed. The electrical energy at
the battery terminals is composed of

  - traction energy from rolling, aerodynamic and gradient resistance,
  - an additive kinetic energy loss per stop-and-go cycle (scheduled stops
    and unscheduled traffic events),
  - auxiliary loads: base auxiliaries, cabin heating and battery thermal
    management (BTMS).

All parameters are read from config.py. All energy methods return Wh.
"""

import math

import numpy as np

import config


class EnergyModel:
    """Energy consumption model of a battery-electric bus (parameters from config.py)."""

    def __init__(self):
        # Vehicle and environment
        self.mass_empty = config.BUS_MASS_EMPTY_KG
        self.max_passengers = config.MAX_PASSENGERS
        self.avg_pax_weight = config.AVG_PASSENGER_WEIGHT_KG
        self.payload_factor = config.PAYLOAD_FACTOR
        self.gravity = config.GRAVITY
        self.air_density = config.AIR_DENSITY
        self.front_area = config.FRONTAL_AREA_SQM
        self.drag_coeff = config.DRAG_COEFFICIENT
        self.rolling_res = config.ROLLING_RESISTANCE

        # Powertrain
        self.eff_drive = config.EFF_DRIVETRAIN
        self.eff_recup = config.EFF_RECUPERATION

        # Auxiliary and thermal loads
        self.temp_out = config.TEMP_OUTSIDE
        self.temp_in = config.TEMP_INSIDE
        self.p_base = config.P_BASE_W
        self.c_hvac = config.C_HVAC_W_PER_K
        self.dt_hvac_on = config.DT_HVAC_ON_K
        self.use_diesel_heater = config.USE_DIESEL_HEATER
        self.p_btms = config.P_BTMS_W
        self.deadhead_heat_mult = config.DEADHEAD_HEATING_MULTIPLIER

        # Kinematics and traffic
        self.min_moving_fraction = config.MIN_MOVING_TIME_FRACTION
        self.traffic_events_per_km = config.TRAFFIC_EVENTS_PER_KM

    # -------------------------------------------------------------------------
    # Vehicle mass
    # -------------------------------------------------------------------------
    def get_vehicle_mass(self, is_deadhead: bool = False) -> float:
        """
        Return the vehicle mass [kg].

        m = m_empty + n_pax * phi * m_pax, with phi = 0 on deadhead trips.
        """
        p_factor = 0.0 if is_deadhead else self.payload_factor
        return self.mass_empty + (self.max_passengers * p_factor * self.avg_pax_weight)

    # -------------------------------------------------------------------------
    # Speeds
    # -------------------------------------------------------------------------
    def calculate_commercial_speed_kmh(self, distance_m: float, duration_s: float) -> float:
        """
        Return the commercial speed [km/h]: trip distance divided by the
        scheduled trip duration (including standing time at stops).
        """
        if duration_s <= 0:
            return 0.0
        return (distance_m / 1000.0) / (duration_s / 3600.0)

    def calculate_running_speed_kmh(self, distance_m: float, duration_s: float, standing_time_s: float) -> float:
        """
        Return the running speed [km/h]: trip distance divided by the moving
        time, i.e. the scheduled trip duration minus the expected standing
        time at the intermediate stops.

        Returns NaN if the moving time falls below MIN_MOVING_TIME_FRACTION
        of the scheduled duration (implausible timetable data); the caller
        reports these trips.
        """
        moving_time_s = duration_s - standing_time_s
        if moving_time_s < self.min_moving_fraction * duration_s or moving_time_s <= 0:
            return float("nan")
        return distance_m / moving_time_s * 3.6

    # -------------------------------------------------------------------------
    # Auxiliary and thermal loads
    # -------------------------------------------------------------------------
    def calculate_hvac_power_components(self, duration_s: float,
                                        is_deadhead: bool = False) -> tuple[float, float, float, float]:
        """
        Return the auxiliary energy demand over a time interval [Wh].

        Heating power:
            P_heat = c_HVAC * max(0, (T_in - T_out) - dT_on) * k_DH
        with k_DH = DEADHEAD_HEATING_MULTIPLIER on deadhead trips, else 1.
        Heating energy is assigned to the battery or to the diesel heater
        depending on USE_DIESEL_HEATER.

        Returns
        -------
        tuple of float
            (base_aux_wh, cabin_heating_electric_wh, cabin_heating_diesel_wh, btms_wh)
        """
        if duration_s <= 0:
            return 0.0, 0.0, 0.0, 0.0

        heating_modifier = self.deadhead_heat_mult if is_deadhead else 1.0
        delta_t = max(0, self.temp_in - self.temp_out)
        delta_t_above_threshold = max(0, delta_t - self.dt_hvac_on)
        p_thermal_heating = self.c_hvac * delta_t_above_threshold * heating_modifier

        base_aux_energy_wh = self.p_base * (duration_s / 3600.0)
        thermal_heating_energy_wh = p_thermal_heating * (duration_s / 3600.0)
        btms_energy_wh = self.p_btms * (duration_s / 3600.0)

        if self.use_diesel_heater:
            return base_aux_energy_wh, 0.0, thermal_heating_energy_wh, btms_energy_wh
        return base_aux_energy_wh, thermal_heating_energy_wh, 0.0, btms_energy_wh

    # -------------------------------------------------------------------------
    # Traction
    # -------------------------------------------------------------------------
    def calculate_segment_traction_energy(self, distance_m: float, gradient_pct: float,
                                          speed_kmh: float, is_deadhead: bool = False) -> float:
        """
        Return the traction energy at the battery terminals for a road
        segment driven at constant speed [Wh].

            F_roll = m * g * cos(theta) * c_rr
            F_aero = 0.5 * rho * c_d * A * v^2
            F_grad = m * g * sin(theta),   theta = arctan(gradient / 100)
            P_mech = (F_roll + F_aero + F_grad) * v

        P_el = P_mech / eta_drive for P_mech > 0 (traction) and
        P_el = P_mech * eta_rec for P_mech <= 0 (recuperation). Recuperation
        power is not limited.
        """
        if distance_m <= 0 or speed_kmh <= 0:
            return 0.0

        speed_ms = speed_kmh / 3.6
        duration_s = distance_m / speed_ms
        angle_rad = math.atan(gradient_pct / 100.0)
        current_mass = self.get_vehicle_mass(is_deadhead)

        f_roll = current_mass * self.gravity * math.cos(angle_rad) * self.rolling_res
        f_aero = 0.5 * self.air_density * self.drag_coeff * self.front_area * (speed_ms ** 2)
        f_grad = current_mass * self.gravity * math.sin(angle_rad)

        f_mechanical_total = f_roll + f_aero + f_grad
        p_mech = f_mechanical_total * speed_ms

        if p_mech > 0:
            p_electric = p_mech / self.eff_drive
        else:
            p_electric = p_mech * self.eff_recup

        return p_electric * (duration_s / 3600.0)

    def calculate_traction_energy_profile(self, distances_m: np.ndarray, gradients_pct: np.ndarray,
                                          speed_kmh: float, is_deadhead: bool = False) -> np.ndarray:
        """
        Vectorised form of calculate_segment_traction_energy for all segments
        of a shape driven at one constant speed. Returns the traction energy
        per segment [Wh]; segments with zero length return 0.
        """
        if speed_kmh <= 0:
            return np.zeros(len(distances_m))
        speed_ms = speed_kmh / 3.6
        angle_rad = np.arctan(gradients_pct / 100.0)
        current_mass = self.get_vehicle_mass(is_deadhead)

        f_total = (current_mass * self.gravity * np.cos(angle_rad) * self.rolling_res
                   + 0.5 * self.air_density * self.drag_coeff * self.front_area * speed_ms ** 2
                   + current_mass * self.gravity * np.sin(angle_rad))
        p_mech = f_total * speed_ms
        p_electric = np.where(p_mech > 0, p_mech / self.eff_drive, p_mech * self.eff_recup)
        duration_s = np.divide(distances_m, speed_ms)
        return np.where(distances_m > 0, p_electric * (duration_s / 3600.0), 0.0)

    # -------------------------------------------------------------------------
    # Stop-and-go losses
    # -------------------------------------------------------------------------
    def calculate_stop_penalty_energy(self, speed_kmh: float, is_deadhead: bool = False) -> float:
        """
        Return the net energy loss of one complete stop-and-go cycle [Wh].

            dE = 0.5 * m * v^2 * (1 / eta_drive - eta_rec)

        Deceleration to standstill recovers eta_rec of the kinetic energy,
        re-acceleration requires 1 / eta_drive of it. Returns 0 on deadhead
        trips.
        """
        if is_deadhead or speed_kmh <= 0:
            return 0.0

        speed_ms = speed_kmh / 3.6
        current_mass = self.get_vehicle_mass(is_deadhead)
        kinetic_energy_j = 0.5 * current_mass * (speed_ms ** 2)
        net_loss_factor = (1.0 / self.eff_drive) - self.eff_recup

        return (kinetic_energy_j * net_loss_factor) / 3600.0

    def get_stop_service_params(self, category: str) -> tuple[float, float]:
        """
        Return (stop_probability [-], dwell_time_s [s]) of the stop service
        profile assigned to a route category (config.CATEGORY_STOP_PROFILE).
        """
        profile = config.CATEGORY_STOP_PROFILE.get(category, config.DEFAULT_STOP_PROFILE)
        params = config.STOP_SERVICE_PARAMS[profile]
        return params["stop_probability"], params["dwell_time_s"]

    def calculate_traffic_event_penalty_energy(self, distance_m: float, speed_kmh: float,
                                               is_deadhead: bool = False) -> float:
        """
        Return the expected stop-and-go loss from unscheduled traffic events
        on a road segment [Wh].

            E = (distance / 1000) * TRAFFIC_EVENTS_PER_KM * dE_cycle

        with dE_cycle from calculate_stop_penalty_energy. Returns 0 on
        deadhead trips.
        """
        if distance_m <= 0 or is_deadhead:
            return 0.0

        dist_km = distance_m / 1000.0
        single_event_penalty_wh = self.calculate_stop_penalty_energy(speed_kmh, is_deadhead=is_deadhead)
        return dist_km * self.traffic_events_per_km * single_event_penalty_wh
