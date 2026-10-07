# Mahalanobis OOD detection and the novelty gate over five splits

Seeds 0, 1, 2, 3, 4 of the pooled embeddings. Cells: mean over the seeds of the per-seed value, with the sample standard deviation over the seeds in parentheses. AUROC columns: mean Mahalanobis AUROC over the conditions of the tier. Rejection columns: share of patches rejected by the novelty gate (tau_ood at the 95th percentile of the validation scores), mean over the tasks; ID rej.: in-distribution test patches; far rej.: test patches of the far donor task; artefact rej.: NCT-CRC-HE artefact patches.

| Encoder | far-OOD | near-OOD categorical | near-OOD grading | artefact | ID rej. | far rej. | artefact rej. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lunit | 1.000 (0.000) | 0.969 (0.001) | 0.555 (0.013) | 0.994 (0.002) | 0.053 (0.010) | 1.000 (0.000) | 0.985 (0.003) |
| CTransPath | 0.999 (0.001) | 0.987 (0.001) | 0.548 (0.015) | 0.996 (0.001) | 0.066 (0.012) | 1.000 (0.001) | 0.984 (0.002) |
| CONCH | 0.993 (0.001) | 0.981 (0.001) | 0.553 (0.011) | 0.993 (0.001) | 0.058 (0.009) | 0.963 (0.005) | 0.975 (0.005) |
| Hibou-B | 0.998 (0.001) | 0.981 (0.001) | 0.572 (0.008) | 0.995 (0.002) | 0.058 (0.009) | 0.997 (0.002) | 0.989 (0.003) |
| Phikon | 1.000 (0.000) | 0.996 (0.001) | 0.551 (0.011) | 0.998 (0.001) | 0.058 (0.012) | 1.000 (0.000) | 0.998 (0.002) |
| Phikon-v2 | 1.000 (0.000) | 0.991 (0.001) | 0.551 (0.008) | 0.992 (0.002) | 0.055 (0.013) | 1.000 (0.000) | 0.955 (0.014) |
| Hibou-L | 0.982 (0.003) | 0.896 (0.002) | 0.567 (0.006) | 0.966 (0.005) | 0.055 (0.009) | 0.927 (0.007) | 0.832 (0.008) |
| Virchow2 | 0.998 (0.001) | 0.996 (0.001) | 0.576 (0.014) | 0.997 (0.001) | 0.061 (0.009) | 0.993 (0.003) | 0.992 (0.003) |
| UNI2 | 0.999 (0.000) | 0.984 (0.001) | 0.570 (0.012) | 0.996 (0.001) | 0.069 (0.014) | 1.000 (0.000) | 0.988 (0.003) |
| H-optimus-0 | 1.000 (0.000) | 0.998 (0.000) | 0.550 (0.009) | 0.999 (0.001) | 0.061 (0.013) | 1.000 (0.000) | 0.997 (0.003) |
| Midnight | 0.998 (0.000) | 0.997 (0.001) | 0.555 (0.021) | 0.998 (0.001) | 0.063 (0.012) | 0.998 (0.001) | 0.998 (0.002) |
| DINOv2-nat | 0.882 (0.005) | 0.756 (0.001) | 0.529 (0.008) | 0.912 (0.002) | 0.053 (0.006) | 0.524 (0.012) | 0.674 (0.017) |
| ImageNet-ViT | 0.922 (0.006) | 0.812 (0.003) | 0.525 (0.007) | 0.909 (0.003) | 0.055 (0.006) | 0.573 (0.011) | 0.641 (0.017) |
