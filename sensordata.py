import mujoco
import numpy as np
"""
this script inspects the different contact points of the quadruped robot 
"""

model = mujoco.MjModel.from_xml_path('mjcf/flat_scene.xml')
data = mujoco.MjData(model)

joint_vel_start = model.sensor("FL_hip_velocity_sensor").id
joint_vel_end = model.sensor("RR_calf_velocity_sensor").id

for i in range(model.ngeom):
    print(i, model.geom(i).name)

for i in range(data.ncon):

    contact = data.contact[i]
    print('contact', i)
    print('dist', contact.dist)
    print('geom1', contact.geom1, model.geom_id2name(contact.geom1))
    print('geom2', contact.geom2, model.geom_id2name(contact.geom2))

    geom2_body = model.geom_bodyid[data.contact[i].geom2]
    print(' Contact force on geom2 body', data.cfrc_ext[geom2_body])
    print('norm', np.sqrt(np.sum(np.square(data.cfrc_ext[geom2_body]))))

    c_array = np.zeros(6, dtype=np.float64)
    print('c_array', c_array)
    mujoco.functions.mj_contactForce(model, data, i, c_array)
    print('c_array', c_array)
