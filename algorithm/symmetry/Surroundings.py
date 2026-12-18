import numpy as np
from algorithm.lattice.Lattice import Lattice

class Surroundings:
    def __init__(self, lattice: Lattice):
        self.lattice = lattice
        xdim, ydim, zdim = lattice.dimensions
        self.max_dim = max(xdim, ydim, zdim)
        self.SCALE = 100

        # note: rel is a cube of coordinates centered at (0,0,0)
        r = np.arange(-self.max_dim, self.max_dim + 1, dtype=np.int32)
        x, y, z = np.meshgrid(r, r, r, indexing="ij")
        self.rel = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)  # (K, 3)

    
    # first column of a surroundings label: what kind of point it is
    CARGO_POINT = 0
    FEATURE_POINT = 1

    def voxel_surroundings2(self, voxel) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the cargo and feature points in a cube of voxels around the supplied one.
        The cube is (2*max_dim+1)^3 voxels, where max_dim is the largest dimension of the lattice.
        Every voxel in it gives one cargo point, and one point for each of its features
        (see Voxel's features). A feature that several voxels list at the same point
        with the same label is one shared object, so it gives one point.
        The returned arrays are ordered such that coords[i] corresponds to cargos[i].

        Args:
            voxel: Voxel or voxel.id corresponding to what you want the surroundings of
        Returns:
            coords: (N, 3) int array, coordinates of the points relative to the supplied
                    voxel's center, times SCALE
            cargos: (N, 2) int array, the label of each point: (CARGO_POINT, cargo type)
                    or (FEATURE_POINT, feature label)
        """
        v = self.lattice.get_voxel(voxel)
        rel = self.rel

        # get coordinates into our original 'absolute' lattice bounds
        abs_xyz = rel + np.array(v.coords, dtype=np.int32)
        abs_x = abs_xyz[:,0] % self.lattice.xdim
        abs_y = abs_xyz[:,1] % self.lattice.ydim
        abs_z = abs_xyz[:,2] % self.lattice.zdim

        # collect coordinates and cargos
        K = rel.shape[0]
        coords = np.empty((K, 3), dtype=np.float32)
        cargos = np.empty((K,), dtype=np.int32)
        feature_points = set()  # {(x, y, z, label)}, scaled to ints so shared features merge
        for i in range(K):
            # we get the original voxel from the absolute coordinate system
            og_voxel = self.lattice.get_voxel((int(abs_x[i]), int(abs_y[i]), int(abs_z[i])))

            # but construct the surroundings from our relative (translated) one
            coords[i, 0] = float(rel[i, 0]) + float(og_voxel.cargo_coords[0])
            coords[i, 1] = float(rel[i, 1]) + float(og_voxel.cargo_coords[1])
            coords[i, 2] = float(rel[i, 2]) + float(og_voxel.cargo_coords[2])
            cargos[i] = og_voxel.cargo

            for offset, label in og_voxel.features:
                feature_points.add((
                    int(round((float(rel[i, 0]) + offset[0]) * self.SCALE)),
                    int(round((float(rel[i, 1]) + offset[1]) * self.SCALE)),
                    int(round((float(rel[i, 2]) + offset[2]) * self.SCALE)),
                    label,
                ))

        coords_i = np.rint(coords * self.SCALE).astype(np.int32)
        labels = np.stack([np.full(K, self.CARGO_POINT, dtype=np.int32), cargos], axis=1)
        if feature_points:
            points = np.array(sorted(feature_points), dtype=np.int32)
            coords_i = np.concatenate([coords_i, points[:, :3]])
            labels = np.concatenate([
                labels,
                np.stack([np.full(len(points), self.FEATURE_POINT, dtype=np.int32), points[:, 3]], axis=1),
            ])
        return coords_i, labels

    def rotate(self, surr_dict: dict[tuple[float, float, float], int], rotation) -> dict[tuple[float, float, float], int]:
        """
        accepts a surroundings dictionary (coords: cargo) and rotates each coordinate 
        based on the supplied rotation function
        """
        # convert coords and materials to their own np.arrays
        surr_keys = np.array(list(surr_dict.keys()))
        surr_values = list(surr_dict.values())

        # apply rotation
        rot_surr_keys = rotation(surr_keys)
        rot_surr_keys = np.round(rot_surr_keys, 2)
        rot_surr = {tuple(key): value for key, value in zip(rot_surr_keys, surr_values)}

        return rot_surr
    
    def rotate2(self, coords: np.ndarray, rotation) -> np.ndarray:
        """
        accepts a surroundings coordinates array (N, 3) and rotates each coordinate 
        based on the supplied rotation function

        returns an array of the same shape as the input
        """
        rot_coords = rotation(coords)
        return np.rint(rot_coords).astype(np.int32)

    def canonicalize(self, coords: np.ndarray, cargos: np.ndarray):
        """
        Turn (coords, cargos) into a canonical order so we can compare with array_equal.
        - rounds coords to kill float noise
        - sorts rows lexicographically by (x,y,z), then by label, so that points at the
          same place (e.g. a cargo and a feature) always come out in the same order
        """
        # c = np.round(coords, decimals=decimals)

        # lexsort wants keys last-to-first
        label_keys = tuple(cargos[:, j] for j in reversed(range(cargos.shape[1]))) if cargos.ndim == 2 else (cargos,)
        order = np.lexsort(label_keys + (coords[:, 2], coords[:, 1], coords[:, 0]))
        return coords[order], cargos[order]

if __name__ == "__main__":
    from algorithm.lattice.Voxel import Voxel

    # a sample oriented lattice
    # --- layer 0 ---
    v0 = Voxel(coords=(0,0,0), cargo=1, cargo_coords=(0,0,0))
    v1 = Voxel(coords=(1,0,0), cargo=1, cargo_coords=(0,0,-0.5))
    v2 = Voxel(coords=(0,1,0), cargo=1, cargo_coords=(0,0,-0.5))
    v3 = Voxel(coords=(1,1,0), cargo=1, cargo_coords=(0,0,0))

    # --- layer 1 ---
    v4 = Voxel(coords=(0,0,1), cargo=2, cargo_coords=(0,0,0.5))
    v5 = Voxel(coords=(1,0,1), cargo=2, cargo_coords=(0,0,0))
    v6 = Voxel(coords=(0,1,1), cargo=2, cargo_coords=(0,0,0))
    v7 = Voxel(coords=(1,1,1), cargo=2, cargo_coords=(0,0,0.5))

    voxels = [v0, v1, v2, v3, v4, v5, v6, v7]

    # test creating lattice from unit cell and not from unit cell ✅
    lattice = Lattice(voxels, is_unit_cell=False)
        
    surr = Surroundings(lattice)
    v0_surr = surr.voxel_surroundings(0)

    print(v0_surr)