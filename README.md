# TimeRoute: Adaptive Computational Routing for Multivariate Time Series Forecasting

TimeRoute introduces an adaptive computational routing framework for multivariate time series forecasting that resolves the mismatch between heterogeneous temporal dynamics and static feature allocation. By integrating a distribution-aware dual-track routing mechanism with a linear-complexity global consensus bottleneck and dynamic multi-scale memory, TimeRoute dynamically switches between sparse noise suppression and dense pattern reconstruction while capturing multi-scale periodicities and cross-variable dependencies.

This repository corresponds to the official implementation of the AAAI 2027 paper “TimeRoute: Adaptive Computational Routing for Multivariate Time Series Forecasting.”

<p align="center">
  <img src="TimeRoute.png" alt="TimeRoute Architecture" width="90%">
</p>


## Citation
If you find this work useful, please consider citing our paper:

```bibtex
@inproceedings{lu2027timeroute,
  title={TimeRoute: Adaptive Computational Routing for Multivariate Time Series Forecasting},
  author={Lu, Yao and He, Xiaoyu and Huang, Wenjie},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
