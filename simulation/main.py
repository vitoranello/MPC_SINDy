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

# imports
import numpy as np
import matplotlib.pyplot as plt
from casadi import *
from casadi.tools import *
import sys
import os
rel_do_mpc_path = os.path.join('..', '..')
sys.path.append(rel_do_mpc_path)
import do_mpc
from do_mpc.tools import Timer
import matplotlib.pyplot as plt
from Modelo_de_controle import D2WController

# local imports
from Modelo_dinamico import template_model
from Modelo_MPC import template_mpc
from Simulador import template_simulator

show_animation = True
store_results = True





# target = [-1.8,0,np.deg2rad(315)]
target = [-1,1.2,np.deg2rad(270)]
# target = [1,0.8,3*np.pi/2]




model = template_model()
mpc = template_mpc(model, target)
simulator = template_simulator(model)
estimator = do_mpc.estimator.StateFeedback(model)
X_p_0 = 0
Y_P_0 = 0
Psi_0 = 0
Vx  = 0.0
Vy  = 0.0
Vw  = 0.0
x0 = np.array([X_p_0, Y_P_0, Psi_0, Vx, Vy, Vw]).reshape(-1, 1)
x0 = estimator.make_step(x0)


mpc.x0 = x0
simulator.x0 = x0
mpc.set_initial_guess()

timer = Timer()
optimal_control = []
optimal_states = []
optimal_states.append(x0)
robo2 = D2WController(dt = 0.05)
robo2.set_target(target[0], target[1], target[2])

step = 0
tempo = []
while True:
    timer.tic()
    u0 = mpc.make_step(x0)
    timer.toc()
    tempo.append(timer)
    y_next = simulator.make_step(u0)
    x0 = estimator.make_step(y_next)

    optimal_control.append(u0)
    optimal_states.append(x0)
    
    norm = np.sqrt(pow(x0[1] - target[1], 2) + pow(x0[0] - target[0], 2))
    if step >= 200:
        print("Número máximo de passos atingido!")
        break
    
    if norm <=0.01:
        print("Alvo alcançado!")
        break
    step += 1
    
history_x = []
history_y = []
history_psi = []
step = 0
while (abs(robo2.state[0] - target[0]) > 0.01 or abs(robo2.state[1] - target[1])>0.01):
    state = robo2.update()
    history_x.append(state[0])
    history_y.append(state[1])
    if state[2] > np.pi:
        history_psi.append(state[2] - 2*np.pi)
    elif state[2] < -np.pi:
        history_psi.append(state[2] + 2*np.pi)
    else:
        history_psi.append(state[2])
    
    
    step += 1
    if step >= 200:
        print("Número máximo de passos atingido!")
        break
    
    norm = np.sqrt(pow(state[1] - target[1], 2) + pow(state[0] - target[0], 2))
    
    if norm <= 0.01:
        print("Alvo alcançado!")
        break

t = np.arange(len(history_x)) * robo2.dt


if len(optimal_states) > 0:
    opt_states = np.array([np.ravel(s) for s in optimal_states])
else:
    opt_states = np.empty((0, 6))

if opt_states.size > 0:
    plt.figure(figsize=(10, 8))
    plt.plot(opt_states[:, 0], opt_states[:, 1], label='Trajetória', linewidth=2)
    plt.scatter([opt_states[0, 0]], [opt_states[0, 1]], color='g', label='Início')

    plt.scatter([target[0]], [target[1]], color='r', marker='x', s=100, label='Alvo')
    step_arrow_opt = max(1, int(len(opt_states) / 10))

    # Use same small arrow sizing as history
    arrow_len_opt = 0.08
    arrow_head_opt = 0.03
    for i in range(0, len(opt_states), step_arrow_opt):
        x = opt_states[i, 0]
        y = opt_states[i, 1]
        psi = opt_states[i, 2] if opt_states.shape[1] > 2 else 0.0
        plt.arrow(x, y,
                  arrow_len_opt * np.cos(psi), arrow_len_opt * np.sin(psi),
                  head_width=arrow_head_opt, head_length=arrow_head_opt * 0.6, color='black', alpha=0.6)
    # final orientation arrow (smaller head)
    plt.arrow(opt_states[-1, 0], opt_states[-1, 1],
              arrow_len_opt * np.cos(opt_states[-1, 2]) if opt_states.shape[1] > 2 else 0.0,
              arrow_len_opt * np.sin(opt_states[-1, 2]) if opt_states.shape[1] > 2 else 0.0,
              head_width=arrow_head_opt * 0.9, head_length=arrow_head_opt * 0.5, color='black', label='Orientação')
    plt.title(f'Trajetória MPC\nAlvo: ({target[0]}m, {target[1]}m, {np.degrees(target[2]):.0f}°)')
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.show()

plt.figure(figsize=(10, 8))
plt.plot(history_x, history_y, label='Trajetória', linewidth=2)
plt.scatter([0], [0], color='g', label='Início')

plt.scatter([target[0]], [target[1]], color='r', marker='x', s=100, label='Alvo')

step_arrow = max(1, int(len(history_x) / 10))
arrow_len = 0.08
arrow_head = 0.03

for i in range(0, len(history_x), step_arrow):
    x = history_x[i]
    y = history_y[i]
    psi = history_psi[i]
    plt.arrow(x, y,
              arrow_len * np.cos(psi), arrow_len * np.sin(psi),
              head_width=arrow_head, head_length=arrow_head * 0.6, color='black', alpha=0.6)

plt.arrow(history_x[-1], history_y[-1],
          arrow_len * np.cos(history_psi[-1]), arrow_len * np.sin(history_psi[-1]),
          head_width=arrow_head * 0.9, head_length=arrow_head * 0.5, color='black', label='Orientação')

plt.title(f'Controle PID\nAlvo: ({target[0]}m, {target[1]}m, {np.degrees(target[2]):.0f}°)')
plt.xlabel('X [m]')
plt.ylabel('Y [m]')
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.show()



dt_plot = 0.05
t_plot = np.arange(len(opt_states)) * dt_plot
plt.figure(figsize=(10, 6))
plt.plot(t_plot, opt_states[:, 0], label='X')
plt.plot(t_plot, opt_states[:, 1], label='Y')
plt.plot(t_plot, opt_states[:, 2], label='Psi')
plt.title('X, Y, Psi vs Time (dt=0.05s) - MPC')
plt.xlabel('Time [s]')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.show()

t_plot = np.arange(len(history_x)) * dt_plot

plt.figure(figsize=(10, 6))
plt.plot(t_plot, history_x, label='X')
plt.plot(t_plot, history_y, label='Y')
plt.plot(t_plot, history_psi, label='Psi')
plt.title('X, Y, Psi vs Time (dt=0.05s) - PID')
plt.xlabel('Time [s]')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.show()