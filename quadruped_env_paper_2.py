import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
class Quadruped_Env(gym.Env):
    metadata = {'render_modes' : ['human'], "render_fps": 60}
    def __init__(self, render_mode=None, xml_path=None, enable_curriculum = True):
        super(Quadruped_Env, self).__init__()

        if xml_path is None:
            xml_path = 'mjcf/flat_scene.xml'

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.enable_curriculum = enable_curriculum

        self.render_mode = render_mode
        self.sim = None
        self.step_count = 0
        self.max_steps=1000
        self.dt = 0.02
        self.num_envs = 8

        self.base_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "base"
        )

        #Foot contact ids
        self.fid_fr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "FR_shank_link")
        self.fid_fl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "FL_shank_link")
        self.fid_rr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "RR_shank_link")
        self.fid_rl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "RL_shank_link")

        #Domain Randomization(body mass, friction initial values)
        self.default_friction = self.model.geom_friction[:, 0].copy()
        self.default_body_mass = self.model.body_mass[self.base_body_id]
        self.default_body_masses = self.model.body_mass.copy()
        self.default_body_inertia = self.model.body_inertia.copy()
        self.default_base_ipos = self.model.body_ipos[self.base_body_id].copy()

        # Observation noise (std, physical units). MuJoCo does NOT apply the `noise` attribute of the
        # sensors in the XML, so the noise is added here, to the observation only (rewards use clean values).
        self.add_obs_noise = True
        self.noise_std = {
            "qpos": 0.01,      # rad, encoder
            "qvel": 0.5,       # rad/s, differentiated encoder
            "ang_vel": 0.1,    # rad/s, gyro
            "lin_vel": 0.1,    # m/s, state estimator
            "gravity": 0.02,   # unit-vector components, IMU orientation
        }

        # Random pushes: a horizontal velocity kick applied to the base every few seconds
        self.push_enabled = True
        self.push_speed = 0.3              # max kick (m/s)
        self.push_interval = (200, 400)    # policy steps between pushes (4 - 8 s)
        self.next_push_step = 200

        # Per-episode motor strength scale
        self.motor_strength = np.ones(12)

        # We use the BODY names for collision checking
        self.calves = ["FL_shank_link", "FR_shank_link", "RL_shank_link", "RR_shank_link"]
        self.thighs = ["FL_thigh_link", "FR_thigh_link", "RL_thigh_link", "RR_thigh_link"]

        # We get the BODY IDs
        self.calf_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.calves]
        self.thigh_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.thighs]

        self.q_default = np.array([ 
            0.0, 0.9, -1.8, #FL
            0.0, 0.9, -1.8, #FR
            0.0, 0.9, -1.8, #RL
            0.0, 0.9, -1.8  #RR
        ])

        self.total_timesteps = 0

        self.last_forward_vel = 0.0

        self.prev = 0.0
        self.prev_prev = np.zeros(12)
        self.prev_action = np.zeros(12)

        #target height for foot clearance
        self.target_clearance_height = 0.06
        
        #target angular velocity 
        self.target_ang_velocity = np.array([0.0, 0.0, 0.0])

        #randomizer multiplier for vel 
        self.random_mult = np.array([-1.0, 1.0])

        #maximum robot velocity
        self.max_speed = 1.0

        #Joint ids
        self.adr_lin_vel    = self.model.sensor_adr[self.model.sensor("base_lin_vel").id]
        self.adr_ang_vel    = self.model.sensor_adr[self.model.sensor("base_ang_vel").id]
        self.adr_imu_ori    = self.model.sensor_adr[self.model.sensor("imu_orientation").id]
        self.adr_cf_fl      = self.model.sensor_adr[self.model.sensor("contact_force_FL").id]
        self.adr_cf_fr      = self.model.sensor_adr[self.model.sensor("contact_force_FR").id]
        self.adr_cf_rl      = self.model.sensor_adr[self.model.sensor("contact_force_RL").id]
        self.adr_cf_rr      = self.model.sensor_adr[self.model.sensor("contact_force_RR").id]

        self.adr_force_calf_fl = self.model.sensor_adr[self.model.sensor("FL_calf_force_sensor").id]
        self.adr_force_calf_fr = self.model.sensor_adr[self.model.sensor("FR_calf_force_sensor").id]
        self.adr_force_calf_rl = self.model.sensor_adr[self.model.sensor("RL_calf_force_sensor").id]
        self.adr_force_calf_rr = self.model.sensor_adr[self.model.sensor("RR_calf_force_sensor").id]


        self.joint_names = ["FL_hip_position_sensor", "FL_thigh_position_sensor", "FL_calf_position_sensor",
                            "FR_hip_position_sensor", "FR_thigh_position_sensor", "FR_calf_position_sensor",
                            "RL_hip_position_sensor", "RL_thigh_position_sensor", "RL_calf_position_sensor",
                            "RR_hip_position_sensor", "RR_thigh_position_sensor", "RR_calf_position_sensor"]
        
        self.joint_vels = ["FL_hip_velocity_sensor", "FL_thigh_velocity_sensor", "FL_calf_velocity_sensor",
                           "FR_hip_velocity_sensor", "FR_thigh_velocity_sensor", "FR_calf_velocity_sensor",
                           "RL_hip_velocity_sensor", "RL_thigh_velocity_sensor", "RL_calf_velocity_sensor",
                           "RR_hip_velocity_sensor", "RR_thigh_velocity_sensor", "RR_calf_velocity_sensor"]
        
        self.joint_ids = []
        for name in self.joint_names:
            self.joint_ids.append(self.model.sensor_adr[self.model.sensor(name).id])

        self.joint_vel_ids = []
        for name in self.joint_vels:
            self.joint_vel_ids.append(self.model.sensor_adr[self.model.sensor(name).id])

        #Initial values
        self.Kp_leg = 25
        self.Kp_hip = 30
        self.Kd_leg = 0.5
        self.Kd_hip = 0.8

        self.q_range_leg = np.array([0.25, 0.4, 0.65])
        self.q_range = np.tile(self.q_range_leg, 4)
        
        self.kp_leg = np.array([self.Kp_leg, self.Kp_leg, self.Kp_hip])
        self.Kp = np.tile(self.kp_leg, 4)

        self.kd_leg = np.array([self.Kd_leg, self.Kd_leg, self.Kd_hip])
        self.Kd = np.tile(self.kd_leg, 4)

        assert self.model.nu == 12, "Expected 12 torque actuators"

        #Air time for feet
        self.air_time = np.array([0.0, 0.0, 0.0, 0.0]) #(FL, FR, RL, RR)
        self.last_contact_state = np.array([0.0, 0.0, 0.0, 0.0])
        self.air_time_threshold = 0.2   # swing duration (s) that earns zero reward
        self.air_time_max = 0.4         # cap on counted swing duration (s)
        self.air_time_weight = 2.0

        #default command velocity
        self.command = np.array([0.6, 0.0, 0.0])

        self.site_ids = {
            "FL": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "FL_foot"),
            "FR": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "FR_foot"),
            "RL": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "RL_foot"),
            "RR": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "RR_foot"),
        }

        # Used to measure foot clearance above the terrain below the foot (ray cast from the foot site).
        # The foot geom belongs to the shank body, which is excluded from the ray.
        self.foot_body_ids = {"FL": self.fid_fl, "FR": self.fid_fr, "RL": self.fid_rl, "RR": self.fid_rr}
        self.foot_radius = self.model.geom_size[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "FL")][0]

        # Initialize last_action
        self.last_action = np.zeros(12)
        self.prev_contacts = [False, False, False, False]

        self.torque_limit = self.model.actuator_ctrlrange[:, 1]

        self.render_mode = render_mode
        self.viewer=None
        

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32) #.Box for continuos and .Discrete for discrete
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(55,), dtype=np.float32)
        
        self.reset()

    def _site_address(self, name):
        site_id = self.model.sensor(name).id
        return self.model.sensor_adr[site_id]

    def _site_velocity(self, site_name):
        site_id = self.site_ids[site_name]
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_SITE,
            site_id,
            vel,
            0
        )
        return vel[:3]

    def _get_body_ang_vel(self):
        # base_ang_vel sensor is in the world frame; rotate it into the base frame so that
        # [0], [1], [2] are the roll, pitch and yaw rates.
        world_ang_vel = self.data.sensordata[self.adr_ang_vel : self.adr_ang_vel + 3]
        R = self.data.xmat[self.base_body_id].reshape(3, 3)   # base -> world
        return R.T @ world_ang_vel

    def _get_body_lin_vel(self):
        # base_lin_vel sensor is in the world frame; rotate it into the base frame so that
        # [0] is forward, [1] is left and [2] is up relative to the robot. The velocity command
        # is expressed in this frame.
        world_lin_vel = self.data.sensordata[self.adr_lin_vel : self.adr_lin_vel + 3]
        R = self.data.xmat[self.base_body_id].reshape(3, 3)   # base -> world
        return R.T @ world_lin_vel

    def _get_rpy(self):
        # Mujoco Quat is [w, x, y, z]
        q = self.data.qpos[3:7]
        w, x, y, z = q[0], q[1], q[2], q[3]
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if np.abs(sinp) >= 1:
            pitch = np.sign(sinp) * (np.pi / 2) # Use 90 degrees if out of range
        else:
            pitch = np.arcsin(sinp)

        # Yaw (z-axis rotation) - WE CALCULATE IT BUT DON'T RETURN IT
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)

        return np.array([roll, pitch])
    
    def _contact_state(self, fid, idx, update):
        force = self.data.sensordata[fid : fid + 3]
        site_id = self.site_ids[("FL", "FR", "RL", "RR")[idx]]
        R_site = self.data.site_xmat[site_id].reshape(3, 3)
        z_force = -(R_site @ force)[2]   # world-frame vertical ground force (sensor sign is flipped)
        if self.prev_contacts[idx]:
            contact = z_force > 2.0   # stay contact
        else:
            contact = z_force > 8.0   # enter contact

        if update:
            self.prev_contacts[idx] = contact
        return contact

    def _foot_height(self, site_name):
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        return self.data.site_xpos[site_id][2]

    def _foot_clearance(self, site_name):
        # Height of the foot sole above the terrain directly below it (not world-frame z).
        site_id = self.site_ids[site_name]
        origin = self.data.site_xpos[site_id].copy()
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(
            self.model, self.data, origin, np.array([0.0, 0.0, -1.0]),
            None, 1, self.foot_body_ids[site_name], geomid
        )
        if dist < 0:   # nothing below the foot
            return origin[2] - self.foot_radius
        return max(dist - self.foot_radius, 0.0)

    def _get_curriculum(self):
        #Only uses curriculum if enable_curriculum is true
        if self.enable_curriculum:
            t = self.total_timesteps * self.num_envs
            # curriculum to gradually increase the penalties as the training goes on. Done using cos(wt) where w uses the the total training steps.
            if t <= 25e6:
                k = 1 - np.cos(2 * np.pi * 1e-8 * t)
            else:
                k = 1
        else:
            k = 1
        return k
    
    def _get_obs(self):
        qpos = [self.data.sensordata[self.joint_ids[i]] for i in range(len(self.joint_ids))]
        qvel = [self.data.sensordata[self.joint_vel_ids[i]] for i in range(len(self.joint_vel_ids))]

        base_lin_vel = self._get_body_lin_vel()
        base_ang_vel = self._get_body_ang_vel()

        #Contact addresses
        c_fl = self._contact_state(self.adr_cf_fl, 0, False)
        c_fr = self._contact_state(self.adr_cf_fr, 1, False)
        c_rl = self._contact_state(self.adr_cf_rl, 2, False)
        c_rr = self._contact_state(self.adr_cf_rr, 3, False)

        contacts = np.array([c_fl, c_fr, c_rl, c_rr]).astype(np.float32)

        lin_vel_commands = self.command
        ang_vel_command = self.target_ang_velocity
    
        projected_gravity = self.data.sensordata[self.adr_imu_ori : self.adr_imu_ori + 4]
        w, x, y, z = projected_gravity
        g_x = 2*(x*z - w*y)
        g_y = 2*(y*z + w*x)
        g_z = 1 - 2*(x*x + y*y)

        gravity = np.array([g_x, g_y, g_z])

        if self.add_obs_noise:
            n = self.noise_std
            qpos = np.asarray(qpos) + np.random.normal(0.0, n["qpos"], 12)
            qvel = np.asarray(qvel) + np.random.normal(0.0, n["qvel"], 12)
            base_ang_vel = base_ang_vel + np.random.normal(0.0, n["ang_vel"], 3)
            base_lin_vel = base_lin_vel + np.random.normal(0.0, n["lin_vel"], 3)
            gravity = gravity + np.random.normal(0.0, n["gravity"], 3)

        last_action = self.last_action
        '''
        observations contain:
        joint positions(12)
        joint velocities(12)
        base angular velocity(3)
        base linear velocity(3)
        gravity from the projected gravity(3)
        last action(12)
        contacts of the feet(4)
        velocity command(3)
        ang velocity command(3)

        Overall dimensions :- 55

        '''
        obs = np.concatenate([
            qpos,
            qvel,
            base_ang_vel,
            base_lin_vel,
            gravity,
            last_action,
            contacts,
            lin_vel_commands,
            ang_vel_command
        ])

        return obs.astype(np.float32)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0) 
        q_des = self.q_default + action * self.q_range

        if self.push_enabled and self.step_count == self.next_push_step:
            angle = np.random.uniform(0.0, 2 * np.pi)
            speed = np.random.uniform(0.0, self.push_speed)
            self.data.qvel[0] += speed * np.cos(angle)   # free-joint linear velocity is in the world frame
            self.data.qvel[1] += speed * np.sin(angle)
            self.next_push_step += np.random.randint(self.push_interval[0], self.push_interval[1])

        for _ in range(20):
            q = [self.data.sensordata[self.joint_ids[i]] for i in range(len(self.joint_ids))]
            qd = [self.data.sensordata[self.joint_vel_ids[i]] for i in range(len(self.joint_vel_ids))]
            torques = self.Kp * (q_des - q) - self.Kd * qd
            torques = np.clip(torques, -self.torque_limit, self.torque_limit) * self.motor_strength
            self.data.ctrl[:] = torques
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        self.total_timesteps += 1

        self.prev_prev = self.prev_action.copy()

        self.prev_action = self.last_action.copy()

        # FIX 1: Update action BEFORE observation
        self.last_action = action.copy()
        
        obs = self._get_obs()
        
        # Reward
        reward, reward_terms, penalty_terms, body_state = self._compute_reward(torques, action, self.prev_action, self.prev_prev)
        terminated = self._is_fallen()
        truncated = self.step_count >= self.max_steps
        if terminated or truncated:
            print("-------REWARD TERMS------")
            print(f"Forward Reward: {reward_terms['r_forward']}")
            print(f"Ang Vel Reward: {reward_terms['r_ang_vel']}")
            print(f"Pose Penalty: {penalty_terms['r_pose']}")
            print(f"Angular(XY) Penalty: {penalty_terms['r_omega_xy']}")
            print(f"Smoothness Penalty: {penalty_terms['r_smooth']}")
            print(f"Z Velocity Penalty: {penalty_terms['r_z_vel']}")
            print(f"Height Penalty: {penalty_terms['r_height']}")
            print(f"Slip Penalty: {penalty_terms['r_slip']}")
            print(f"Clearance Penalty: {penalty_terms['r_clear']}")
            print("------TOTAL REWARD------")
            print(reward)
            print(f"Total Timesteps: {self.total_timesteps * self.num_envs}")
            print("------ COMMANDS --------")
            print(f"LIN VEL COMMAND: {self.command}")
            print(f"body vel: {body_state['body_vel'][0]}x, {body_state['body_vel'][1]}y, {body_state['body_vel'][2]}z")
            print(f"ANG VEL COMMAND: {self.target_ang_velocity}")
            print(f"Angular Velocity : {body_state['ang_vel'][0]}x, {body_state['ang_vel'][1]}y, {body_state['ang_vel'][2]}z")
            print("------------------------")
            
        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        #Random values for friction (the effective contact friction is the max of the two geoms, so floor and feet are scaled together)
        friction_mult = np.random.uniform(0.5, 1.25)
        self.model.geom_friction[:, 0] = self.default_friction * friction_mult

        #Random link masses: base +-15%, other links +-10%; inertia scales with mass
        mass_mult = np.random.uniform(0.9, 1.1, self.model.nbody)
        mass_mult[self.base_body_id] = np.random.uniform(0.85, 1.15)
        self.model.body_mass[:] = self.default_body_masses * mass_mult
        self.model.body_inertia[:] = self.default_body_inertia * mass_mult[:, None]

        #Random base centre-of-mass offset (+-2 cm in x and y)
        self.model.body_ipos[self.base_body_id] = self.default_base_ipos + np.array(
            [np.random.uniform(-0.02, 0.02), np.random.uniform(-0.02, 0.02), 0.0])
        mujoco.mj_setConst(self.model, self.data)   # refresh derived mass quantities
        mujoco.mj_resetData(self.model, self.data)

        #Random motor strength
        self.motor_strength = np.random.uniform(0.9, 1.1, 12)
        self.next_push_step = np.random.randint(self.push_interval[0], self.push_interval[1])

        #Random values for Kp in +- 5 for dynamic randomization(only for post training)
        self.Kp_leg  = np.random.uniform(23, 27)
        self.Kp_hip = np.random.uniform(28, 32)

        #Random values for Kd in += 0.1 for dyanamic randomization (onlt for post training)
        
        self.Kd_leg = np.random.uniform(0.5, 0.7)
        self.Kd_hip = np.random.uniform(0.7, 0.8)

        self.kp_leg = np.array([self.Kp_leg, self.Kp_leg, self.Kp_hip])
        self.Kp = np.tile(self.kp_leg, 4)
        
        self.kd_leg = np.array([self.Kd_leg, self.Kd_leg, self.Kd_hip])
        self.Kd = np.tile(self.kd_leg, 4)

        # 1. Reset Internal State
        self.step_count = 0
        self.last_action = np.zeros(12)  # Clear history
        self.prev_action = np.zeros(12)
        self.prev_prev = np.zeros(12)
        self.prev = 0.0
        self.prev_contacts = [False, False, False, False]
        self.air_time = np.zeros(4)

        # 2. Randomize Command while gradually increasing the range of the randomness
        if self.enable_curriculum:
            if self.total_timesteps * self.num_envs <= 10e6:
                target_vx = np.random.uniform(0.3, 0.5)
                target_vy = np.random.uniform(0.3, 0.5)
                target_wz = np.random.uniform(0.0, 0.5)
            else:
                target_vx = np.random.uniform(0.0, 1.0)
                target_vy = np.random.uniform(0.0, 1.0)
                target_wz = np.random.uniform(0.0, 1.0)
        else:
            target_vx = np.random.uniform(0.0, 1.0)
            target_vy = np.random.uniform(0.0, 1.0)
            target_wz = np.random.uniform(0.0, 1.0)

        vx_mult = np.random.choice(self.random_mult)
        vy_mult = np.random.choice(self.random_mult)
        wz_mult = np.random.choice(self.random_mult)

        speed = np.hypot(target_vx, target_vy)
        if speed > self.max_speed:
            scale = self.max_speed / speed
            target_vx *= scale
            target_vy *= scale
        self.command = np.array([vx_mult*target_vx, vy_mult*target_vy, 0.0]) 
        self.target_ang_velocity = np.array([0.0, 0.0, wz_mult*target_wz])

        # 3. Reset Pose (Standing)
        self.data.qpos[7:19] = self.q_default
        self.data.qpos[2] = 0.3  
        self.data.qpos[3:7] = [1, 0, 0, 0] 

        # 4. Add Noise (Domain Randomization)
        self.data.qpos[7:19] += np.random.uniform(-0.05, 0.05, 12)
        self.data.qvel[6:18] = np.random.uniform(-0.5, 0.5, 12) #changed to only the [6:18] and increased the noise from 0.1

        # 5. Stabilize
        mujoco.mj_forward(self.model, self.data)
        
        # 6. Get first observation
        obs = self._get_obs()
        return obs, {}
    
    def _compute_reward(self, torques, action, prev_action, prev_prev):

        q = [self.data.sensordata[self.joint_ids[i]] for i in range(len(self.joint_ids))]
        qd = [self.data.sensordata[self.joint_vel_ids[i]] for i in range(len(self.joint_vel_ids))]

        body_vel = self._get_body_lin_vel() #this was world frame ig
        ang_vel = self._get_body_ang_vel()

        forward_vel = body_vel[0]
        self.last_forward_vel = forward_vel

        #FORWARD VELOCITY REWARD
        error = (body_vel[0] - self.command[0])**2 + (body_vel[1] - self.command[1])**2
        r_forward = 8.0 * np.exp(- 5*error) #changed from 8.0

        #Angular Velocity Tracking 
        error_ang_vel = (ang_vel[2] - self.target_ang_velocity[2])**2
        r_ang_vel = 2.5 * np.exp(- 5*error_ang_vel)

        #Height penalty
        z_length = self.data.qpos[2]
        r_height = - 50* (z_length - 0.27)**2

        #Z velocity Penalty
        
        z_vel = body_vel[2]
        r_z_vel = -10* (z_vel - self.command[2])**2

        #Action Smoothness Penalty
        r_smooth = -1.0 * np.sum(np.square(action - prev_action)) - 0.5*np.sum(np.square(action - prev_prev))

        #Roll and pitch penalties 
        r_omega_xy = -1.5 * (ang_vel[0]**2 + ang_vel[1]**2) #changed from -1.5

        c_fl = self._contact_state(self.adr_cf_fl, 0, True)
        c_fr = self._contact_state(self.adr_cf_fr, 1, True)
        c_rl = self._contact_state(self.adr_cf_rl, 2, True)
        c_rr = self._contact_state(self.adr_cf_rr, 3, True)

        v_fl = self._site_velocity("FL")
        v_fr = self._site_velocity("FR")
        v_rr = self._site_velocity("RR")
        v_rl = self._site_velocity("RL")

        r_slip = 0.0

        for contact, vel in ((c_fl, v_fl), (c_fr, v_fr), (c_rl, v_rl), (c_rr, v_rr)):
            if contact:
                slip_speed = vel[0]**2 + vel[1]**2
                r_slip -= 0.07 * slip_speed

        '''
        contact_arr = np.array([c_fl, c_fr, c_rl, c_rr], dtype=bool)
        self.air_time[~contact_arr] += self.dt
        first_contact = (self.air_time > 0.0) & contact_arr
        air_time_capped = np.minimum(self.air_time, self.air_time_max)
        r_air_time = np.sum((air_time_capped - self.air_time_threshold) * first_contact)
        cmd_active = (np.linalg.norm(self.command[:2]) > 0.1) or (abs(self.target_ang_velocity[2]) > 0.1)
        r_air_time = self.air_time_weight * r_air_time if cmd_active else 0.0
        self.air_time[contact_arr] = 0.0
        '''

        clearance_error = 0
        contacts = [
            (c_fl, "FL"),
            (c_fr, "FR"),
            (c_rl, "RL"),   
            (c_rr, "RR")
        ]
        cmd_active = (np.linalg.norm(self.command[:2]) > 0.1) or (abs(self.target_ang_velocity[2]) > 0.1)
        if cmd_active:
            for contact, name in contacts:
                if not contact:
                    height = self._foot_clearance(name)
                    velocity = self._site_velocity(name)
                    v_xy = (velocity[0]**2 + velocity[1]**2)**0.5
                    clearance_error += (height - self.target_clearance_height)**2 * (v_xy**0.5)

        r_clear = -25.0 * clearance_error 

        #Joint Pose penalty
        r_pose = -0.03 * np.sum((q - self.q_default)**2)

        penalties = r_smooth + r_pose + r_omega_xy + r_height + r_z_vel + r_slip + r_clear

        total = r_forward + r_ang_vel + penalties

        penalty_terms = {
            "r_smooth": r_smooth,
            "r_pose" : r_pose,
            "r_z_vel" : r_z_vel,
            "r_height" : r_height,
            "r_omega_xy" : r_omega_xy,
            "r_slip" : r_slip,
            "r_clear" : r_clear
        }

        reward_terms = {
            "r_forward" : r_forward,
            "r_ang_vel" : r_ang_vel,
        }

        body_state = {
            "body_vel" : body_vel,
            "ang_vel" : ang_vel
        }

        return total, reward_terms, penalty_terms, body_state

    # TERMINATION CONDITION
    def _is_fallen(self):
        z_height = self.data.qpos[2]
        roll, pitch = self._get_rpy()
        if np.abs(roll) > np.deg2rad(29) or np.abs(pitch) > np.deg2rad(34) or z_height < 0.18:
            return True
        return False

    def render(self, mode='human'):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        else:
            self.viewer.sync()
