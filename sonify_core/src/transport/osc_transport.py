"""
OSCTransport: the SoundEngineTransport implementation that talks to SonoBox
over OSC. Semantically-named methods (set_sonification_params, sonify_ascan,
sonify_ilm_rpe, start_recording/stop_recording, send_debug_message, ...) are
thin wrappers over transport.osc_raw_client.OSC_Transmitt_Process's raw OSC
message senders — see that module's docstring for the wire format.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from transport.osc_raw_client import OSC_Transmitt_Process

OFFSETS = [[1, 0], [0, 1], [1, 1]]


class OSCTransport:
    """SoundEngineTransport implementation backed by a python-osc UDP client to SonoBox."""

    def __init__(self, ip: str = "127.0.0.1", port: int = 12001):
        self._raw = OSC_Transmitt_Process(ip, port)
        self._node_id_cache: dict[tuple[int, int], tuple[int, int, int]] | None = None

    # ------------------------------------------------------------------
    # SoundEngineTransport
    # ------------------------------------------------------------------

    def set_sonification_params(
        self,
        config,
        means,
        std,
        damping,
        classes,
        *,
        remove_diags=True,
        target_classes=[2, 3],
        weaken_links=True,
        separate_plates=False,
    ) -> None:
        """
        Push this session's full mass/stiffness/damping grid to SonoBox over
        OSC — called once at session start, after initialize_sound_model_setup.
        `means`/`std`/`damping` are (num_nodes_y, num_nodes_x) arrays (mass,
        stiffness, damping respectively); `classes` is the matching per-node
        tissue-class grid.
        """
        H, W = means.shape
        node_id_cache = self._node_id_for_grid(H, W)

        if separate_plates:
            plate_id = _compute_plate_ids(classes)
            for a, b in _compute_springs_to_remove(plate_id, OFFSETS):
                self._raw.oscTransmittProc_remove_spring(a, b)
            for m in _compute_fixed_masses(plate_id):
                self.send_fixed_mass_node(m)

        for (i, j), nid in node_id_cache.items():
            if i == 0 or i == H - 1 or j == 0 or j == W - 1:
                self._raw.oscTransmittProc_OSC_Param(nid, oscMass=means[i, j] * 4 + 1e-2)
            else:
                self._raw.oscTransmittProc_OSC_Param(nid, oscMass=means[i, j] + 1e-2)

        for i in range(H):
            for j in range(W):
                cid = classes[i, j]
                nid1 = node_id_cache[(i, j)]

                for di, dj in OFFSETS:
                    ni, nj = i + di, j + dj
                    if ni >= H or nj >= W:
                        continue

                    nid2 = node_id_cache[(ni, nj)]
                    cid2 = classes[ni, nj]

                    stf = (std[i, j] * std[ni, nj]) ** 0.5
                    dmp = 0.5 * (damping[i, j] + damping[ni, nj])

                    if cid != cid2:
                        dmp = max(damping[i, j], damping[ni, nj])
                        if weaken_links:
                            stf *= 0.5
                            dmp *= 1.2

                    if remove_diags and di == 1 and dj == 1 and cid not in target_classes:
                        stf = 0
                        dmp = 0

                    self._raw.oscTransmittProc_SprD_Param(nid1, nid2, sprStf=stf, sprDmp=dmp)

    def sonify_ascan(self, forces, *, separate_f_components: bool = False, ramp: bool = False) -> None:
        """Send one A-scan's per-node force magnitudes to SonoBox."""
        if separate_f_components:
            for i in range(len(forces[0])):
                self._raw.ocsTransmittProc_MultiToggleSep(list(forces[:, i, :].flatten()), ramp=ramp)
        else:
            for i in range(len(forces[0])):
                self._raw.ocsTransmittProc_MultiToggle(list(forces[:, i]), ramp=ramp)

    def sonify_ilm_rpe(self, f_ilm: float, f_rpe: float) -> None:
        """Send this frame's ILM/RPE boundary force values to SonoBox."""
        self._raw.ocsTransmittProc_ToggleILM_RPE(f_ilm, f_rpe)

    def set_jitter(self, amplitude_jitter: float, cutoff_jitter: float, rate: float = 5.0, enabled: bool = True) -> None:
        self._raw.oscTransmittProc_SetJitter(amplitude_jitter, cutoff_jitter, rate, enabled)

    def start_recording(self, recording_path: str) -> None:
        print("Starting recording...")
        self._raw.oscTransmittProc_RecordStart(recording_path)

    def stop_recording(self) -> None:
        print("Stopping recording...")
        self._raw.oscTransmittProc_RecordEnd()

    def send_debug_message(self, message: str) -> None:
        self._raw.oscTransmittProc_Debug_message(message)

    # ------------------------------------------------------------------
    # Additional OSC surface (SonoBox's ocs.pde supports these; not part of
    # SoundEngineTransport since nothing in the pipeline currently calls
    # them, but kept available for direct use / future modes).
    # ------------------------------------------------------------------

    def sonify_with_force_and_pos(self, force, target_node, num_nodes_x: int = 16) -> None:
        driver_node = f"m_{target_node[1]}_{target_node[0]}_0"
        listener_node = f"m_{num_nodes_x - 1}_{target_node[0]}_0"
        self._raw.oscTransmittProc_Toggle_with_force_and_driver_idx(force, driver_node, listener_node)

    def send_rescale_params(self, stiff, damp) -> None:
        self._raw.oscTransmittProc_RescaleParams(stiff, damp)

    def send_fixed_mass_node(self, line) -> None:
        self._raw.oscTransmittProc_FixNode(line)

    def move_listener_node(self, line) -> None:
        self._raw.oscTransmittProc_MoveListener(line)

    def set_crackle_params(self, density, gain) -> None:
        density = max(0.0, min(density, 10.0))
        gain = max(0.0, min(gain, 5.0))
        self._raw.oscTransmittProc_SetCrackle(density, gain)

    def set_amfm_params(self, def_value) -> None:
        self._raw.oscTransmittProc_SetAMFM(def_value)

    def reset_amfm_params(self) -> None:
        self._raw.oscTransmittProc_ResetAMFM()

    def set_effective_stiffening_params(
        self,
        stiffness_matrix,
        damping_matrix=None,
        classes=None,
        remove_diags: bool = True,
        target_classes=[2, 3],
        weaken_links: bool = False,
    ) -> None:
        """
        Updates only the stiffness/damping parameters for springs in the
        physical model — used to map rest-distance changes (tissue
        deformation) to updated stiffness values, with the same combination
        logic as set_sonification_params.
        """
        H, W = stiffness_matrix.shape
        node_id_cache = self._node_id_for_grid(H, W)

        for i in range(H):
            for j in range(W):
                nid1 = node_id_cache[(i, j)]
                cid = classes[i, j] if classes is not None else 0

                for di, dj in OFFSETS:
                    ni, nj = i + di, j + dj
                    if ni >= H or nj >= W:
                        continue

                    nid2 = node_id_cache[(ni, nj)]
                    cid2 = classes[ni, nj] if classes is not None else 0

                    stiffness = min(stiffness_matrix[i, j], stiffness_matrix[ni, nj])
                    damping = min(damping_matrix[i, j], damping_matrix[ni, nj]) if damping_matrix is not None else 0.0001

                    if classes is not None and cid != cid2:
                        if damping_matrix is not None:
                            damping = max(damping_matrix[i, j], damping_matrix[ni, nj])
                        if weaken_links:
                            stiffness *= 0.5
                            damping *= 1.2

                    if remove_diags and di == 1 and dj == 1 and cid not in target_classes:
                        stiffness = 0
                        damping = 0

                    self._raw.oscTransmittProc_SprD_Param(nid1, nid2, sprStf=float(stiffness), sprDmp=float(damping))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _node_id_for_grid(self, H: int, W: int) -> dict[tuple[int, int], tuple[int, int, int]]:
        """Builds (i, j) -> (i, j, 0) node-id tuples once per instance and reuses them (grid size is fixed for a session)."""
        if self._node_id_cache is None:
            self._node_id_cache = {(i, j): (i, j, 0) for i in range(H) for j in range(W)}
        return self._node_id_cache


# ---------------------------------------------------------------------------
# Pure plate/spring topology helpers (no OSC I/O), used by
# set_sonification_params's separate_plates option.
# ---------------------------------------------------------------------------

def _compute_plate_ids(classes):
    H, W = classes.shape
    plate_id = -np.ones_like(classes, dtype=int)
    current_id = 0

    for i in range(H):
        for j in range(W):
            if plate_id[i, j] != -1:
                continue

            q = deque([(i, j)])
            plate_id[i, j] = current_id
            class_value = classes[i, j]

            while q:
                y, x = q.popleft()
                for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        if plate_id[ny, nx] == -1 and classes[ny, nx] == class_value:
                            plate_id[ny, nx] = current_id
                            q.append((ny, nx))

            current_id += 1

    return plate_id


def _compute_springs_to_remove(plate_id, offsets):
    H, W = plate_id.shape
    springs_to_remove = []

    for i in range(H):
        for j in range(W):
            for dy, dx in offsets:
                ni, nj = i + dy, j + dx
                if 0 <= ni < H and 0 <= nj < W:
                    if plate_id[i, j] != plate_id[ni, nj]:
                        springs_to_remove.append(((i, j, 0), (ni, nj, 0)))

    return springs_to_remove


def _compute_fixed_masses(plate_id):
    fixed = set()
    H, W = plate_id.shape

    for p in np.unique(plate_id):
        ys, xs = np.where(plate_id == p)
        top, bottom = ys.min(), ys.max()
        left, right = xs.min(), xs.max()
        for c in [(top, left), (top, right), (bottom, left), (bottom, right)]:
            fixed.add((c[0], c[1], 0))

    return list(fixed)
