"""12 muscle synergies (6 DOFs x 2 directions) computed from the muscle moment arms."""
import mujoco
import numpy as np

DOF_NAMES = ("pitch1", "roll1", "yaw1", "pitch2", "roll2", "yaw2")


class MuscleSynergies:
    def __init__(self, model, threshold=0.1):
        self.labels = [f"{n}+" for n in DOF_NAMES] + [f"{n}-" for n in DOF_NAMES]
        self.moment_arms = self.compute_moment_arms(model)          # (n_muscles, 6), metres
        G = self.moment_arms
        S = np.concatenate([np.clip(G, 0, None), np.clip(-G, 0, None)], axis=1)
        S = S / S.max(axis=0, keepdims=True)
        S[S < threshold] = 0.0
        S = S / np.maximum(S.sum(axis=1, keepdims=True), 1.0)
        self.matrix = S.astype(np.float32)                           # (n_muscles, 12)

    @property
    def n(self):
        return self.matrix.shape[1]

    def activations(self, levels):
        """Synergy levels in [0, 1] (shape (12,)) -> muscle activations in [0, 1]."""
        return np.clip(self.matrix @ levels, 0.0, 1.0)

    @staticmethod
    def compute_moment_arms(model):
        """Moment arm of every muscle on each independent DOF at the neutral pose.

        Moving an independent DOF by h also moves its coupled aux joints by c * h
        (the equality constraints), so the whole chain is moved together. The
        moment arm is -dL/dq: a muscle that shortens when q grows pulls q up.
        """
        data = mujoco.MjData(model)
        chain = {n: [(model.joint(n).qposadr[0], 1.0)] for n in DOF_NAMES}
        for e in range(model.neq):
            aux, master, gain = model.eq_obj1id[e], model.eq_obj2id[e], model.eq_data[e][1]
            chain[model.joint(master).name].append((model.jnt_qposadr[aux], gain))

        h = 1e-4
        arms = np.zeros((model.nu, len(DOF_NAMES)))
        for j, name in enumerate(DOF_NAMES):
            q_plus, q_minus = model.qpos0.copy(), model.qpos0.copy()
            for adr, gain in chain[name]:
                q_plus[adr] += gain * h
                q_minus[adr] -= gain * h
            dL = MuscleSynergies.muscle_lengths(model, data, q_plus) - MuscleSynergies.muscle_lengths(model, data, q_minus)
            arms[:, j] = -dL / (2 * h)
        return arms

    @staticmethod
    def muscle_lengths(model, data, qpos):
        """Length of every muscle at pose qpos."""
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        return data.actuator_length.copy()
