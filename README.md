# Event-Triggered Gain Scheduling of 2 × 2 Linear Hyperbolic PDEs via Neural Operators

This repository implements event-triggered gain scheduling for linear hyperbolic PDEs with space- and time-varying coupling coefficients. Offline, a DeepONet learns the map from the coefficients of a frozen plant to its four backstepping kernels. Online, the controller evaluates the trained operator at each triggering time and holds the resulting gains until the next update.

## Training-data generation

We generate **40,000 frozen plants**, allocating **32,000** to training and **4,000** each to validation and testing. Each plant is described by $\Phi=(\lambda,\mu,\bar{\sigma}^+,\bar{\sigma}^-,q)$, where $\lambda$ and $\mu$ are the transport speeds, $\bar{\sigma}^+$ and $\bar{\sigma}^-$ are the frozen coupling profiles, and $q=1.2$ is the boundary reflection coefficient.

The baseline speed family is

$$
\lambda(x)=1+a_\lambda\sin(\pi k_\lambda x),\qquad
\mu(x)=2+a_\mu\cos(\pi k_\mu x),
$$

with amplitudes $a_\lambda,a_\mu\in[0.3,0.5]$ and frequencies $k_\lambda,k_\mu\in[1,4]$. To diversify the speed profiles, we also use polynomials, exponentials, sums of sinusoids, Gaussian peaks or dips, smooth random fields, and convex combinations of two such profiles. The speeds satisfy $0.5\leq\lambda(x)\leq1.5$ and $1.5\leq\mu(x)\leq2.5$ for all $x\in[0,1]$.

We sample the coupling profiles from exponential, sinusoidal, cubic polynomial, affine, and squared hyperbolic secant families. The last family includes bumps with movable centers and bumps centered at the boundary. [The sampling configuration](configs/sampling.json) specifies the parameter ranges and sampling proportions for each split.

For each frozen plant, we compute the four reference kernels $K^{uu},K^{uv},K^{vu},K^{vv}$ on the triangular domain

$$
\mathcal{D}=\{(x,\xi)\mid 0\leq \xi\leq x\leq 1\}.
$$

The uniform grid has spacing $h=0.01$, with 101 nodes in each coordinate and 5,151 points in $\mathcal{D}$. We discretize the kernel equations along characteristics and solve the resulting sparse linear systems with SciPy's `spsolve`. The online numerical controller uses the same solver.

## DeepONet and training

The branch network reads each of the four coefficient profiles at 101 equally spaced sensors and appends $q$, giving $4\times101+1=405$ inputs. The trunk network maps the query point $(x,\xi)$ to a shared basis for all four kernels.

| Network | Input | Layer widths |
| --- | --- | --- |
| Branch | Sampled profiles and $q$ | `405 → 512 → 512 → 512 → 512` |
| Trunk | $(2x-1,2\xi-1)$ | `2 → 256 → 256 → 128` |

Both networks use $\tanh$ in their hidden layers. We split the branch output into four vectors of length 128. Each vector is paired with the trunk output through an inner product and a learned scalar bias. We standardize the inputs and kernel values using training-set statistics.

We train for 2,000 epochs with AdamW, a batch size of 128 plants, weight decay $10^{-5}$, and a gradient norm limit of 10. The learning rate starts at $10^{-3}$ and halves every 200 epochs. Each batch shares 1,024 query points, including 256 sampled explicitly from the boundary of $\mathcal{D}$. We minimize the mean squared error of the standardized kernels and select the checkpoint with the lowest validation mean squared error in physical units.

## Run the workflow

The pinned dependencies target Ubuntu 22.04 (x86-64), Python 3.10, and PyTorch 2.7.1 with CUDA 12.8. From the repository root, create a virtual environment and install the dependencies.

```bash
python3.10 -m venv "$HOME/.venvs/noetc"
source "$HOME/.venvs/noetc/bin/activate"
python -m pip install -r requirements.txt
```

For a complete run, including environment checks, a small training example, data generation, training, evaluation, closed-loop simulations, timing, and export, run

```bash
bash run_workflow.sh all
```

To run individual stages, use the commands below. Run `main` before `delay` because the delay study uses the kernel computation times measured in the main simulation. The trigger parameters are defined in [configs/experiment.json](configs/experiment.json).

```bash
bash run_workflow.sh verify
bash run_workflow.sh data
bash run_workflow.sh train
bash run_workflow.sh evaluate
bash run_workflow.sh main
bash run_workflow.sh delay
bash run_workflow.sh accuracy
bash run_workflow.sh timing
```

The `data` stage uses four worker processes by default. Set `DATA_WORKERS` to change this number. The `train` stage checks GPU memory before starting a new run. For a fresh run, use new output directories. To resume interrupted training with the same dataset and settings, run

```bash
python -u train.py --resume runs/mixed_40000/last.pt
```


## Citation

```bibtex
@misc{zhang2026eventtriggered,
  title         = {Event-Triggered Gain Scheduling of {$2 \times 2$} Linear Hyperbolic {PDEs} via Neural Operators (Full Version)},
  author        = {Zhang, Yihuai and Auriol, Jean and Espitia, Nicolas and Yu, Huan},
  year          = {2026},
  eprint        = {2606.31052},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  url           = {https://arxiv.org/pdf/2606.31052}
}
```
## Contact

Feel free to email me for further discussion at [yzhang169@connect.hkust-gz.edu.cn](mailto:yzhang169@connect.hkust-gz.edu.cn)
