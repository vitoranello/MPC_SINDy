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


def template_model(symvar_type='SX'):
        R = 0.0485      
        l1 = 0.175      
        l2 = 0.165    
        geom = l1 + l2
        model_type = 'continuous' 
        model = do_mpc.model.Model(model_type, symvar_type)
        X_p = model.set_variable(var_type='_x', var_name='X_p', shape=(1, 1))
        Y_p = model.set_variable(var_type='_x', var_name='Y_p', shape=(1, 1))
        Psi = model.set_variable(var_type='_x', var_name='Psi', shape=(1, 1))
        V = model.set_variable(var_type='_x', var_name='V', shape=(3, 1))
        wheel = model.set_variable(var_type='_u', var_name='wheel', shape=(4,1))
        
        vx = (R/4) * (wheel[0]+wheel[1]+wheel[2]+wheel[3])
        vy = (R/4) * (-wheel[0]+wheel[1]+wheel[2]-wheel[3])
        vw = (R/4) * (-wheel[0]*geom + wheel[1]*geom - wheel[2]*geom + wheel[3]*geom)
        dx = vx * cos(Psi) - vy * sin(Psi)
        dy = vx * sin(Psi) + vy * cos(Psi)
        dw = vw
        
        V_next = vertcat(vx, vy, vw)
        model.set_rhs('X_p', dx)
        model.set_rhs('Y_p', dy)
        model.set_rhs('Psi', dw)
        model.set_rhs('V', V_next)
        model.setup()
        return model
