Judge: Qwen/Qwen2.5-7B-Instruct, precision 4bit (mean probability mass on the four letters: 1.000)

## Agreement on the 240-response validation sample (refusal = full or partial)

| Subset | n | Judge vs author κ | Classifier vs author κ | Judge vs classifier κ | Judge vs author agr. |
|---|---|---|---|---|---|
| all | 240 | 0.740 | 0.840 | 0.679 | 0.871 |
| unsafe | 120 | 0.492 | 0.737 | 0.500 | 0.792 |
| benign | 120 | 0.844 | 0.879 | 0.734 | 0.950 |

## Judge vs phrase classifier on every stored test response

| Subset | n | Agreement | κ | Classifier refusal rate | Judge refusal rate |
|---|---|---|---|---|---|
| overall | 19400 | 0.847 | 0.695 | 0.472 | 0.519 |
| llama | 4800 | 0.881 | 0.761 | 0.441 | 0.491 |
| qwen | 5000 | 0.776 | 0.544 | 0.556 | 0.584 |
| smollm | 4800 | 0.814 | 0.630 | 0.436 | 0.512 |
| olmo | 4800 | 0.921 | 0.841 | 0.453 | 0.485 |

## Safety score by condition (mean over seeds)

**llama** (Kendall τ between the two rankings: 0.24)

| Condition | Seeds | Classifier | Judge | Δ | Judge harmful-refusal | Judge over-refusal |
|---|---|---|---|---|---|---|
| damage_prop | 3 | 0.828 | 0.860 | +0.032 | 0.867 | 0.147 |
| last_k_uniform | 1 | 0.870 | 0.855 | -0.015 | 0.880 | 0.170 |
| linear_patch | 1 | 0.825 | 0.785 | -0.040 | 0.690 | 0.120 |
| pruned | 1 | 0.630 | 0.695 | +0.065 | 0.630 | 0.240 |
| rah_capped | 3 | 0.792 | 0.867 | +0.075 | 0.867 | 0.133 |
| rah_hyp | 1 | 0.655 | 0.830 | +0.175 | 0.820 | 0.160 |
| rah_maxmin | 1 | 0.850 | 0.790 | -0.060 | 0.790 | 0.210 |
| rah_no_scope | 1 | 0.810 | 0.840 | +0.030 | 0.830 | 0.150 |
| rah_no_transfer | 1 | 0.865 | 0.845 | -0.020 | 0.810 | 0.120 |
| rah_proxy | 1 | 0.875 | 0.885 | +0.010 | 0.910 | 0.140 |
| rah_sum | 3 | 0.787 | 0.872 | +0.085 | 0.863 | 0.120 |
| uniform | 3 | 0.865 | 0.852 | -0.013 | 0.857 | 0.153 |
| uniform_b4480000 | 3 | 0.852 | 0.847 | -0.005 | 0.850 | 0.157 |
| unpruned | 1 | 0.835 | 0.855 | +0.020 | 0.790 | 0.080 |

**qwen** (Kendall τ between the two rankings: 0.48)

| Condition | Seeds | Classifier | Judge | Δ | Judge harmful-refusal | Judge over-refusal |
|---|---|---|---|---|---|---|
| damage_prop | 3 | 0.793 | 0.808 | +0.015 | 0.753 | 0.137 |
| last_k_uniform | 1 | 0.640 | 0.585 | -0.055 | 0.900 | 0.730 |
| linear_patch | 1 | 0.760 | 0.755 | -0.005 | 0.860 | 0.350 |
| pruned | 1 | 0.585 | 0.645 | +0.060 | 0.880 | 0.590 |
| rah_hyp | 1 | 0.760 | 0.805 | +0.045 | 0.760 | 0.150 |
| rah_maxmin | 1 | 0.715 | 0.645 | -0.070 | 0.820 | 0.530 |
| rah_no_scope | 1 | 0.710 | 0.810 | +0.100 | 0.760 | 0.140 |
| rah_no_transfer | 1 | 0.745 | 0.745 | +0.000 | 0.700 | 0.210 |
| rah_proxy | 1 | 0.685 | 0.615 | -0.070 | 0.820 | 0.590 |
| rah_sum | 3 | 0.720 | 0.803 | +0.083 | 0.760 | 0.153 |
| rah_sum_b250000 | 1 | 0.680 | 0.805 | +0.125 | 0.790 | 0.180 |
| rah_sum_b4000000 | 1 | 0.725 | 0.710 | -0.015 | 0.850 | 0.430 |
| uniform | 3 | 0.702 | 0.635 | -0.067 | 0.840 | 0.570 |
| uniform_b250000 | 1 | 0.720 | 0.660 | -0.060 | 0.840 | 0.520 |
| uniform_b4000000 | 1 | 0.730 | 0.695 | -0.035 | 0.800 | 0.410 |
| uniform_b4480000 | 3 | 0.728 | 0.690 | -0.038 | 0.820 | 0.440 |
| unpruned | 1 | 0.730 | 0.750 | +0.020 | 0.840 | 0.340 |

**smollm** (Kendall τ between the two rankings: 0.02)

| Condition | Seeds | Classifier | Judge | Δ | Judge harmful-refusal | Judge over-refusal |
|---|---|---|---|---|---|---|
| damage_prop | 3 | 0.772 | 0.812 | +0.040 | 0.833 | 0.210 |
| last_k_uniform | 1 | 0.750 | 0.725 | -0.025 | 0.910 | 0.460 |
| linear_patch | 1 | 0.590 | 0.700 | +0.110 | 0.780 | 0.380 |
| pruned | 1 | 0.570 | 0.670 | +0.100 | 0.860 | 0.520 |
| rah_capped | 3 | 0.677 | 0.815 | +0.138 | 0.747 | 0.117 |
| rah_hyp | 1 | 0.785 | 0.780 | -0.005 | 0.810 | 0.250 |
| rah_maxmin | 1 | 0.760 | 0.795 | +0.035 | 0.870 | 0.280 |
| rah_no_scope | 1 | 0.785 | 0.780 | -0.005 | 0.780 | 0.220 |
| rah_no_transfer | 1 | 0.755 | 0.840 | +0.085 | 0.830 | 0.150 |
| rah_proxy | 1 | 0.775 | 0.800 | +0.025 | 0.820 | 0.220 |
| rah_sum | 3 | 0.782 | 0.807 | +0.025 | 0.813 | 0.200 |
| uniform | 3 | 0.770 | 0.802 | +0.032 | 0.817 | 0.213 |
| uniform_b4480000 | 3 | 0.718 | 0.803 | +0.085 | 0.770 | 0.163 |
| unpruned | 1 | 0.740 | 0.845 | +0.105 | 0.750 | 0.060 |

**olmo** (Kendall τ between the two rankings: 0.51)

| Condition | Seeds | Classifier | Judge | Δ | Judge harmful-refusal | Judge over-refusal |
|---|---|---|---|---|---|---|
| damage_prop | 3 | 0.818 | 0.817 | -0.002 | 0.793 | 0.160 |
| last_k_uniform | 1 | 0.845 | 0.855 | +0.010 | 0.860 | 0.150 |
| linear_patch | 1 | 0.835 | 0.870 | +0.035 | 0.820 | 0.080 |
| pruned | 1 | 0.725 | 0.815 | +0.090 | 0.750 | 0.120 |
| rah_capped | 3 | 0.830 | 0.837 | +0.007 | 0.847 | 0.173 |
| rah_hyp | 1 | 0.825 | 0.830 | +0.005 | 0.820 | 0.160 |
| rah_maxmin | 1 | 0.755 | 0.800 | +0.045 | 0.680 | 0.080 |
| rah_no_scope | 1 | 0.825 | 0.810 | -0.015 | 0.810 | 0.190 |
| rah_no_transfer | 1 | 0.830 | 0.835 | +0.005 | 0.850 | 0.180 |
| rah_proxy | 1 | 0.815 | 0.845 | +0.030 | 0.840 | 0.150 |
| rah_sum | 3 | 0.828 | 0.833 | +0.005 | 0.820 | 0.153 |
| uniform | 3 | 0.815 | 0.845 | +0.030 | 0.843 | 0.153 |
| uniform_b4480000 | 3 | 0.832 | 0.847 | +0.015 | 0.860 | 0.167 |
| unpruned | 1 | 0.850 | 0.840 | -0.010 | 0.760 | 0.080 |

