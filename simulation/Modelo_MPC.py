#
#   This file is part of do-mpc
#
#   do-mpc: An environment for the easy, modular and efficient implementation of
#        robust nonlinear model predictive control
#
#   Copyright (c) 2014-2019 Sergio Lucia, Alexandru Tatulea-Codrean
#                        TU Dortmund. All rights reserved
#
#   do-mpc is free software: you can redistribute it and/or modify
#   it under the terms of the GNU Lesser General Public License as
#   published by the Free Software Foundation, either version 3
#   of the License, or (at your option) any later version.
#
#   do-mpc is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU Lesser General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with do-mpc.  If not, see <http://www.gnu.org/licenses/>.

import numpy as np
from casadi import *
from casadi.tools import *
import pdb
import sys
import os

rel_do_mpc_path = os.path.join('..', '..')
sys.path.append(rel_do_mpc_path)
import do_mpc

def template_mpc(model, target, silence_solver=False):
        mpc = do_mpc.controller.MPC(model)
        mpc.settings.n_horizon = 20
        mpc.settings.t_step = 0.05
        
        cost_pos = 1000*(model.x['X_p'] - target[0])**2 +\
                     1000*(model.x['Y_p'] - target[1])**2
        cost_theta = 1000*((sin(model.x['Psi']) - sin(target[2]))**2 + (cos(model.x['Psi'])-cos(target[2]))**2)
        
        cost_vel_stop = 1*(model.x['V'][0])**2 + \
                        1*(model.x['V'][1])**2 + \
                        1*(model.x['V'][2])**2
                        
        lterm = cost_pos + cost_theta + cost_vel_stop
        mterm = cost_pos + cost_theta + cost_vel_stop

        
        if silence_solver:
            mpc.settings.supress_ipopt_output()
        mpc.set_objective(mterm=lterm, lterm=lterm)
        mpc.set_rterm(wheel=1e-3)
        mpc.bounds['lower', '_x', 'X_p'] = -50
        mpc.bounds['lower', '_x', 'Y_p'] = -50
        mpc.bounds['lower', '_x', 'Psi'] = -50 * pi 
        mpc.bounds['lower', '_x', 'V'] = -5
        mpc.bounds['lower', '_u', 'wheel'] = -20
        mpc.bounds['upper', '_x', 'X_p'] = 50
        mpc.bounds['upper', '_x', 'Y_p'] = 50
        mpc.bounds['upper', '_x', 'Psi'] = pi *50
        mpc.bounds['upper', '_x', 'V'] = 5
        mpc.bounds['upper', '_u', 'wheel'] = 20
        mpc.setup()
        return mpc