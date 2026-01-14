import numpy as np
import matplotlib.pyplot as plt
import random
import time

class D2WController:
    def __init__(self, x_init=0.0, y_init=0.0, psi_init=0.0, dt=0.01):
        self.R = 0.0485      # Raio da roda
        self.l1 = 0.175      # Distância lateral
        self.l2 = 0.165      # Distância vertical

        self.state = np.array([x_init, y_init, psi_init])
        self.ref = np.array([0.0, 0.0, 0.0])
            
        self.k = 6000.0
        self.k2 = 4000.0

        self.dt = dt
        self.phid = np.zeros(4)

    def set_target(self, x, y, psi):
        """Define o alvo"""
        self.ref = np.array([x, y, psi])

    def d2w_kine(self, x, u, r=0.0485, l1=0.175, l2=0.165):
        """Cinemática Direta (Rodas -> Global)"""
        (x_c, y_c, psi) = x
        (phid_1, phid_2, phid_3, phid_4) = u

        J = np.array([
            [1, 1, 1, 1],
            [-1, 1, 1, -1],
            [-1/(l1+l2), 1/(l1+l2), -1/(l1+l2), 1/(l1+l2)]
        ]) * (r/4)

        T1 = np.array([
            [np.cos(psi), -np.sin(psi), 0],
            [np.sin(psi),  np.cos(psi), 0],
            [0,            0,           1]
        ])

        return T1.dot(J).dot(u)

    def d2w_inv_kine(self,x, r=.0485, l1=.175, l2=.165):
        """Cinemática Inversa (Global -> Rodas)"""
        (xd_c, yd_c, psid) = x

        phid_1 = (1/r)*(xd_c-yd_c - (l1+l2)*psid)
        phid_2 = (1/r)*(xd_c+yd_c + (l1+l2)*psid)
        phid_3 = (1/r)*(xd_c+yd_c - (l1+l2)*psid)
        phid_4 = (1/r)*(xd_c-yd_c + (l1+l2)*psid)

        return phid_1, phid_2, phid_3, phid_4
   


    def control_step(self):
        """Calcula velocidades das rodas para atingir o alvo"""
        psi = self.state[2]
        c_psi = np.cos(psi)
        s_psi = np.sin(psi)
        geom = self.l1 + self.l2

        k11 = (self.k * (c_psi + s_psi)) / self.R
        k12 = -((self.k * (c_psi - s_psi)) / self.R)
        k13 = -((self.k * geom) / self.R)

        k21 = (self.k * (c_psi - s_psi)) / self.R
        k22 = (self.k * (c_psi + s_psi)) / self.R
        k23 = (self.k * geom) / self.R

        k31 = (self.k * (c_psi - s_psi)) / self.R
        k32 = (self.k * (c_psi + s_psi)) / self.R
        k33 = -((self.k2 * geom) / self.R)

        K = np.array([[k11, k12, k13], [k21, k22, k23], [k31, k32, k33]])
        N = K


        # Lei de Controle
        u_wheels = np.zeros(4)
        u_wheels[0:3] = N.dot(self.ref) - K.dot(self.state)
        # Restrição da 4ª roda (Holonômica)
        u_wheels[3] = u_wheels[0] + u_wheels[1] - u_wheels[2]
        
        #Limitação de hardware do robo
        limit = 20
        max_abs = np.max(np.abs(u_wheels))
        if max_abs > limit:
            u_wheels = u_wheels * (limit / max_abs)
        self.phid = u_wheels
        return self.d2w_kine(self.state, u_wheels)

    def update(self):
        """Integração no tempo"""
        vel = self.control_step()        
        self.state[0] += (vel[0]) * self.dt
        self.state[1] += (vel[1]) * self.dt
        self.state[2] += (vel[2]) * self.dt
        print(f"Estado atualizado: {self.state}")
        return self.state