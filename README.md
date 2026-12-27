# CUDA Version of GPU Poisson Reconstruction

Reference: [Poisson Surface Reconstruction](https://hhoppe.com/poissonrecon.pdf) , [Data-Parallel Octrees for Surface Reconstruction](http://kunzhou.net/2010/ParallelOctree-preprint.pdf)

This algorithm reconstruct the surface by inputing the cloud point of the object.

Compared with V1 version of CPU implementation taking about 100s to process Bunny, this version takes 12.2s (including I/O) to process Bunny on RTX A5000 with maxDepth = 8 (depth number start from 0).

Testing environment: Ubuntu 22.04.5 LTS (WSL2), CUDA 12.8, gcc-11

Results with maxDepth = 8:

| Model | Points | Triangles | Time (including I/O) | Mean distance from points to surface |
| ----- | ------ | --------- | -------------------- | ------------------------------------ |
| Bunny | 362,271 | 288,780 | 12.2s | 0.19 voxel |
| Eagle | 796,825 | 226,252 | 10.4s | 0.51 voxel |

Both meshes are closed and have no duplicate vertices.

## Example

### Bunny

<img src="./images/bunny.png" style="zoom:33%;" />

### Eagle

<img src="./images/eagle.png" style="zoom:33%;" />

### Torso

<img src="./images/torso.png" style="zoom:33%;" />
