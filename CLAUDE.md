This repository runs on MIT's Engaging HPC cluster.

- Never run computationally expensive workloads on login nodes.
- Use Slurm to allocate CPU and GPU resources.
- Use mit_normal_gpu for GPU experiments.
- Store model caches and temporary data in ~/orcd/scratch.
- Store large persistent datasets in ~/orcd/pool.
- Do not submit expensive jobs without user approval.
