"""Skeleton definition and a synthetic 3D pose generator.

Poses are produced by forward kinematics over a fixed 17-joint kinematic tree
with randomised bone lengths and joint angles, then projected orthographically
to 2D. No motion-capture data is used, downloaded, or required.

Joint order follows the Human3.6M convention:

    0 pelvis
    1 r_hip      2 r_knee    3 r_ankle
    4 l_hip      5 l_knee    6 l_ankle
    7 spine      8 thorax    9 neck      10 head
   11 l_shoulder 12 l_elbow  13 l_wrist
   14 r_shoulder 15 r_elbow  16 r_wrist

Coordinate frame: x = subject's left, y = up, z = forward.
"""

import numpy as np

JOINT_NAMES = [
    "pelvis",
    "r_hip", "r_knee", "r_ankle",
    "l_hip", "l_knee", "l_ankle",
    "spine", "thorax", "neck", "head",
    "l_shoulder", "l_elbow", "l_wrist",
    "r_shoulder", "r_elbow", "r_wrist",
]

# Parent index per joint; -1 marks the root.
PARENTS = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15])

# Rest-pose bone vectors in millimetres.
BASE_OFFSETS = np.array([
    [0, 0, 0],
    [-80, -100, 0],
    [0, -420, 0],
    [0, -420, 0],
    [80, -100, 0],
    [0, -420, 0],
    [0, -420, 0],
    [0, 150, 0],
    [0, 230, 0],
    [0, 80, 0],
    [0, 130, 0],
    [160, 30, 0],
    [280, 0, 0],
    [250, 0, 0],
    [-160, 30, 0],
    [-280, 0, 0],
    [-250, 0, 0],
], dtype=np.float64)

N_JOINTS = len(JOINT_NAMES)


def _euler_to_matrix(angles):
    """(N, V, 3) euler angles in radians -> (N, V, 3, 3) rotation matrices."""
    cx, cy, cz = (np.cos(angles[..., i]) for i in range(3))
    sx, sy, sz = (np.sin(angles[..., i]) for i in range(3))

    rx = np.stack([
        np.ones_like(cx), np.zeros_like(cx), np.zeros_like(cx),
        np.zeros_like(cx), cx, -sx,
        np.zeros_like(cx), sx, cx,
    ], axis=-1).reshape(angles.shape[:2] + (3, 3))

    ry = np.stack([
        cy, np.zeros_like(cy), sy,
        np.zeros_like(cy), np.ones_like(cy), np.zeros_like(cy),
        -sy, np.zeros_like(cy), cy,
    ], axis=-1).reshape(angles.shape[:2] + (3, 3))

    rz = np.stack([
        cz, -sz, np.zeros_like(cz),
        sz, cz, np.zeros_like(cz),
        np.zeros_like(cz), np.zeros_like(cz), np.ones_like(cz),
    ], axis=-1).reshape(angles.shape[:2] + (3, 3))

    return rz @ ry @ rx


def forward_kinematics(angles, scales):
    """angles: (N, V, 3) rad, scales: (N, V) bone-length multipliers -> (N, V, 3)."""
    n, v = angles.shape[:2]
    rot_local = _euler_to_matrix(angles)
    rot_world = np.zeros((n, v, 3, 3))
    pos = np.zeros((n, v, 3))

    for j in range(v):
        p = PARENTS[j]
        if p < 0:
            rot_world[:, j] = np.eye(3)
            continue
        rot_world[:, j] = rot_world[:, p] @ rot_local[:, j]
        bone = BASE_OFFSETS[j] * scales[:, j, None]
        pos[:, j] = pos[:, p] + np.einsum("nij,nj->ni", rot_world[:, j], bone)

    return pos


def _rotate_y(xyz, theta):
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return np.stack([c * x + s * z, y, -s * x + c * z], axis=-1)


def generate(n_samples, seed=0, noise_std=0.01, occlusion_prob=0.1):
    """Generate a synthetic dataset.

    Returns a dict with:
        k2d   (N, V, 2)  root-relative 2D keypoints in units of torso length
        k3d   (N, V, 3)  root-relative 3D pose in units of torso length
        vis   (N, V)     per-joint visibility, 1.0 or 0.0
    """
    rng = np.random.default_rng(seed)

    # Bone lengths vary per sample and per bone.
    scales = rng.normal(1.0, 0.08, size=(n_samples, N_JOINTS))
    scales[:, 0] = 1.0

    # Limb joints swing more than the spine.
    swing = np.full(N_JOINTS, np.deg2rad(14.0))
    swing[[2, 3, 5, 6]] = np.deg2rad(26.0)   # knees, ankles
    swing[[12, 13, 15, 16]] = np.deg2rad(32.0)  # elbows, wrists

    angles = rng.normal(0.0, 1.0, size=(n_samples, N_JOINTS, 3)) * swing[None, :, None]

    pose3d = forward_kinematics(angles, scales)

    # Random global rotation about the vertical axis makes depth genuinely
    # ambiguous: different 3D poses project to near-identical 2D keypoints.
    pose3d = _rotate_y(pose3d, rng.uniform(-np.pi / 3, np.pi / 3, size=n_samples))

    # Normalise by torso length so the pose is scale invariant.
    torso = np.linalg.norm(pose3d[:, 8] - pose3d[:, 0], axis=-1, keepdims=True)
    pose3d = pose3d / torso[..., None]

    # Orthographic projection onto the image plane.
    k2d = pose3d[..., :2].copy()

    # Detector noise, plus occasional occluded joints that fall back to a
    # noisy position with zero visibility.
    k2d = k2d + rng.normal(0.0, noise_std, size=k2d.shape)
    occluded = rng.random(size=(n_samples, N_JOINTS)) < occlusion_prob
    occluded[:, 0] = False
    k2d[occluded] += rng.normal(0.0, noise_std * 6.0, size=(int(occluded.sum()), 2))

    vis = (~occluded).astype(np.float64)

    return {
        "k2d": k2d.astype(np.float32),
        "k3d": pose3d.astype(np.float32),
        "vis": vis.astype(np.float32),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a synthetic pose dataset.")
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="data/sample.npz")
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--occlusion-prob", type=float, default=0.1)
    args = parser.parse_args()

    data = generate(args.n, seed=args.seed,
                    noise_std=args.noise_std,
                    occlusion_prob=args.occlusion_prob)
    np.savez_compressed(args.out, **data)
    print(f"wrote {args.n} samples to {args.out}")
