# DISTANCE, ANCHOR WEIGHT, AND EFFECTIVE SAMPLE SIZE IN LIME FOR DRONE OBJECT DETECTION: A PRE-SPECIFIED EVALUATION OF HELD-OUT LOCAL FIDELITY

## ABSTRACT

To explain a prediction, Local Interpretable Model-agnostic Explanations (LIME) fits a weighted linear surrogate to perturbed copies of the input. A distance function and a kernel width determine how much weight each copy receives. In image LIME, the perturbation set also contains the unperturbed input. We call it the anchor. This paper examines how the distance function, the anchor share (α), the effective sample size (ESS) and held-out local fidelity (P1) affect one another when LIME explains person and vehicle detections of YOLO11n, a You Only Look Once (YOLO) drone detector. We compared cosine and Euclidean distances in mask and pixel space, together with area-weighted, structural similarity index measure (SSIM)-based and target-location-weighted (hk_2) variants. Kernel widths gave every distance the same ESS over the non-anchor samples. The primary analysis, specified in advance, used a flight unseen by the detector (136 targets, 46 scenes). In the primary test, pixel distances gave a lower P1 than mask distances (Δ = −0.0229, 95% confidence interval [−0.0336, −0.0165]), and this difference came from pixel-cosine. Coefficient stability was practically equivalent, and the size interaction could not be tested. Exploratory analyses indicated that, although the non-anchor ESS was the same, α ranged from 0.005 to 0.449 and the total ESS from 5 to 742. An intercept-only adjustment, also exploratory, raised the unweighted surrogate's P1 by 0.125 and left only 24–33% of the weighting gain. After this adjustment, the pixel–mask difference shrank to −0.010. In a further exploratory analysis, P1 collapsed at narrow kernels when the non-anchor weight mass was small relative to the fixed ridge penalty. With the penalty scaled to this mass, mask-Euclidean P1 at the narrowest kernel rose from −0.123 to 0.765. Distance comparisons in LIME should also report α, the total ESS, the penalty-to-weight-mass ratio and intercept-adjusted fidelity.

**Keywords:** LIME, explainable artificial intelligence, effective sample size, local fidelity, object detection, drone.

## INTRODUCTION

People and vehicles in drone images often cover only a small portion of the frame. Local Interpretable Model-agnostic Explanations (LIME) perturbs the input, stores the model's response and then fits a weighted linear surrogate (Ribeiro et al., 2016). LIME has also been adapted to detectors based on You Only Look Once (YOLO) (Sejr et al., 2021) and to drone images (Zhou et al., 2026).

LIME weights each perturbed sample {{z}} with the kernel in Equation (1),

[EQ1]

> in which {{D}} measures how far the sample lies from the original input and σ sets the width of the kernel (Ribeiro et al., 2016). The original formulation does not specify {{D}} (Ribeiro et al., 2016). LIME is also known to be sensitive to the kernel width (Garreau and von Luxburg, 2020). For this reason, we compared the distances in a design, specified in advance, in which they gave the same effective sample size (ESS) over the non-anchor samples.

The perturbation set has one row that is the unperturbed input. We call it the anchor. At small kernel widths, most of the weight may gather on the instance being explained (Gaudel et al., 2022). Small sample weights also make the ridge penalty dominant (Tan et al., 2023). Our first analysis showed that the equal-ESS design left three quantities uncontrolled. These are the anchor share, the dependence of held-out fidelity on the surrogate intercept, and the interaction of the fixed ridge penalty with the non-anchor weight mass. We do not offer a new distance or explanation method. We measured the extent to which these known mechanisms alter a distance comparison. We also report the negative and inconclusive findings.

## BACKGROUND AND RELATED WORK

The ESS in Equation (2),

[EQ2]

> gives the number of equally weighted samples that a weighted sample is worth (Martino et al., 2017). LEMON applies this quantity within a LIME-style kernel (Qin et al., 2026). For this reason, the use of ESS as a diagnostic in LIME is not a new approach. In our limited search, we found no study that measured the anchor share while comparing distances at equal ESS.

BSED defines the target score of a detection as the best product of box overlap and class probability (Kuroki and Yamasaki, 2024). We used the same score. Det-LIME multiplies the explanation map, after the regression, by a spatial weight that decreases with distance from the center of the detection box (Zhou et al., 2026). Our hk_2 variant puts a comparable weight into the sample kernel. This is a design choice. It is not a new method.

## METHODOLOGY

### Data and detector

We used YOLO11n as the detector (Jocher and Qiu, 2024). On groups held out from training, its recall was 0.94 for vehicles and 0.34 for persons. A data leakage audit showed that the 2026 groups originally planned for evaluation were taken from the training video. We revised the protocol before any evaluation result existed and chose the 2024 flight, the only one unseen by the detector, as the primary set. We split the frames into scenes using thumbnail correlation. The unit of inference is the scene (Table 1). M2 is a second detector with the same architecture, trained with seed 46 and evaluated on a subset of the 2026 groups.

Table 1. Sets used for evaluation.

| Set | Role | Images / scenes / targets | Note |
|---|---|---|---|
| 2024 flight | Primary | 62 / 46 / 136 | Not seen in training or model selection |
| 2026 | Secondary | 268 / 184 / 577 | Close to the training video |
| M2 (2026 subset) | Secondary | 60 / 38 / 112 | Same architecture, training seed 46 |
| Pilot | Selection only | 30 / 20 / 70 | From the validation set |

In the 2024 set, all small objects (< 32 px) were persons (55). Of the 81 large objects, 72 were vehicles. For this reason, class and size are confounded.

### Distances and kernel calibration

We divided each image into about 200 superpixels with simple linear iterative clustering (SLIC) (Achanta et al., 2012). The four main distances we compared were mask-cosine (m_cos), mask-Euclidean (m_euc), pixel-cosine (p_cos) and pixel-Euclidean (p_euc). We added three variants to these. They are one minus the structural similarity index measure (SSIM) (p_ssim) (Wang et al., 2004), a Hamming distance weighted by area (area) and hk_2, whose weights fall away from the target box.

We tuned σ for every object, seed and distance so that the ESS of the 999 non-anchor samples equaled a fraction τ ∈ {0.75, 0.5, 0.25, 0.1, 0.03} of their count. We defined the anchor share as in Equation (3),

[EQ3]

> where {{wa}} is the anchor weight and {{wi}} are the weights of the non-anchor samples. We computed the total ESS, which also includes the anchor, with the same formula (Martino et al., 2017). We also kept an unweighted surrogate and the default kernel width of the reference LIME implementation (σ = 0.25; Ribeiro, 2016).

### Surrogate model and fidelity metrics

We used one ridge surrogate (Hoerl and Kennard, 1970) in all arms. We set the penalty to λ = 1, did not penalize the intercept and kept the anchor in the fit. Our primary measure, P1, was the surrogate's weighted R² on a shared set of held-out masks. P1 was averaged over a mask-type and a pixel-type reference kernel and clipped at −1. Since its numerator is not centered, P1 also favors an intercept near the anchor score. The second measure, P2, was how stable the coefficients stayed across mask seeds. We computed it as the mean Spearman rank correlation of the coefficient vectors over the 10 pairs of seeds, so a higher P2 means a more stable explanation.

### Statistical analysis

We froze the hypotheses, metrics and decision rules before looking at the evaluation data (Nosek et al., 2018). We obtained the confidence intervals (CIs) from a bootstrap that resampled whole scenes (Field and Welsh, 2007). Practical importance was judged with two one-sided tests (Lakens, 2017), with a smallest effect size of interest of δ = 0.02 for P1 and 0.05 for P2. Each contrast received one of four decisions. It was practically different when the 95% CI excluded zero, the 90% CI was not inside (−δ, δ) and |Δ| ≥ δ. It was significant but negligible when the 95% CI excluded zero but the 90% CI was inside (−δ, δ), practically equivalent when only the second condition held, and inconclusive when neither held. H1 tested whether P1 differed between pixel distances and mask distances. H2 asked the same question for P2. H3 examined whether this effect depended on object size. The pilot set led us to select τ* = 0.75. Three exploratory analyses were added once the primary results existed. In E1 we compared anchor share and total ESS, in E2 we matched only the intercept to the anchor score, and in E3 we scaled λ to the non-anchor weight mass, λ = {{Wr}}/{{n}}, where {{Wr}} = (1 − α)({{n}} + 1) and {{n}} = 999 is the number of non-anchor samples.

## RESEARCH AND FINDINGS

**Primary results.** At τ* = 0.75 on the 2024 flight, every distance except pixel-cosine gave a P1 of about 0.80 (Table 2). Under the default kernel width, the pixel distances were effectively unweighted (non-anchor ESS/n = 1.000), whereas mask-Euclidean was local (0.905).

Table 2. Held-out fidelity (P1, 95% CI) and stability (P2) on the 2024 flight. ESS/n is over the non-anchor samples.

| Arm | ESS/n | P1 | P2 |
|---|---|---|---|
| Unweighted | 1.000 | 0.6235 [0.5065, 0.7218] | 0.2150 |
| m_euc, σ = 0.25 (default) | 0.905 | 0.8070 [0.7629, 0.8459] | 0.1559 |
| m_cos, τ = 0.75 | 0.750 | 0.8037 [0.7268, 0.8665] | 0.2009 |
| m_euc, τ = 0.75 | 0.750 | 0.8017 [0.7275, 0.8640] | 0.1996 |
| p_cos, τ = 0.75 | 0.750 | 0.7565 [0.6672, 0.8317] | 0.2037 |
| p_euc, τ = 0.75 | 0.750 | 0.8030 [0.7289, 0.8654] | 0.2035 |
| hk_2, τ = 0.75 | 0.750 | 0.8135 [0.7455, 0.8722] | 0.2261 |

Pixel distances gave a lower P1 than mask distances in H1 (Δ = −0.0229, 95% CI [−0.0336, −0.0165]), and this met our predefined "practically different" rule. The scope of this result is narrow. The difference came from pixel-cosine, since mask- and pixel-Euclidean were practically equivalent. Its practical importance was lost at 2δ and with the scene-cluster median (−0.0127). H2 gave a stability difference of +0.0033 [−0.0006, +0.0072], and the arms were practically equivalent. We could not test H3, since no class had enough objects of both sizes. The hk_2 variant differed from p_euc by +0.0105 [−0.0008, +0.0282], and this comparison was inconclusive. In the secondary sets, the H1 difference had the same sign, but its practical importance was not confirmed.

**Anchor share (E1).** Although the non-anchor ESS was the same, the anchor share and the total ESS differed widely across distances (Table 3). For m_euc and area, the total ESS fell to about 5 and 9 samples. For the other distances it was 599–742.

Table 3. Anchor share and total ESS at τ = 0.75 (2024 flight, seed 0, per-target medians, 1000 samples).

| Arm | Non-anchor ESS/n | α | Total ESS |
|---|---|---|---|
| Unweighted | 1.00 | 0.001 | 1000 |
| m_euc | 0.75 | 0.449 | 4.96 |
| area | 0.75 | 0.326 | 9.35 |
| m_cos | 0.75 | 0.019 | 604 |
| p_euc | 0.75 | 0.020 | 599 |
| p_ssim | 0.75 | 0.013 | 676 |
| hk_2 | 0.75 | 0.011 | 698 |
| p_cos | 0.75 | 0.005 | 742 |

**Intercept (E2).** Adjusting only the intercept raised the unweighted P1 by +0.125 [+0.090, +0.163] in 2024. The gain of the τ = 0.75 arms over the unweighted surrogate fell from +0.133…+0.190 to +0.033…+0.062, and only 24–33% of it remained. This suggests that most of the weighting gain came from the intercept matching the anchor score. The H1 contrast also shrank from −0.023 to −0.010 [−0.015, −0.005].

**Ridge penalty (E3).** With λ = 1, the P1 of m_euc fell below zero at τ = 0.1 and 0.03, and the P1 of area fell below zero at τ = 0.03 (Figure 1, left). When we scaled λ to the non-anchor weight mass, most of the losses disappeared (Figure 1, right). At τ = 0.03, the P1 of m_euc rose from −0.123 to 0.765. The lowest P1 values occurred where the median non-anchor weight mass was smallest (below 1 for m_euc and area). With the scaled penalty, all five distances reached a P1 of 0.75–0.79 at τ = 0.03.

![Figure 1](figure1_EN.png)
Figure 1. Held-out fidelity P1 on the 2024 flight against the non-anchor ESS fraction τ. The left panel shows the fixed ridge penalty λ = 1 (six distances, p_ssim not shown), and the right panel shows the penalty scaled to the non-anchor weight mass {{Wr}}, λ = {{Wr}}/{{n}} (five distances, τ = 0.5 not computed). The τ = 0.75 values on the right are taken from the λ = 1 sweep, where λ made no practical difference.

### Discussion

At equal non-anchor ESS, the distance function sets the weight of the anchor, and for this reason equal ESS does not mean equal locality. At narrow kernels, the collapse tracked the ratio of the non-anchor weight mass to λ, not α itself. This is a measured, finite-sample instance of the mechanisms described by s-LIME and GLIME (Gaudel et al., 2022; Tan et al., 2023).

H1 is a statement about pixel-cosine at τ* = 0.75 on a single flight, and part of it comes from the intercept. H2 showed practically equivalent stability. We could not test H3 because class and size were confounded. On the primary flight, the hk_2 variant was not practically better than pixel-Euclidean.

Because the same default σ left the pixel distances unweighted but made mask-Euclidean local, our recommendation is that σ should not be held fixed across distances. In our view, a comparison should give the non-anchor ESS, the anchor share and the total ESS, and it should either report the ridge penalty relative to the non-anchor weight mass or scale it to that mass. Fidelity should be given both with and without intercept adjustment.

The primary inference rests on a single independent flight with 136 targets in 46 scenes, and we used only one detector, one training seed for the primary model and one segmentation. Person recall was low (0.34). The selected τ* also lies at the upper end of the grid. The E1–E3 analyses are exploratory, and their results should be confirmed in a design specified in advance. P1 shows how faithful the surrogate is, not how useful it is to people.

## CONCLUSION

This study compared LIME distances for a drone detector at equal non-anchor ESS. Pixel distances gave lower held-out fidelity than mask distances, but this result was narrow in scope and shrank after intercept adjustment. In exploratory analyses, the intercept and the ratio of the ridge penalty to the non-anchor weight mass had larger effects, and the anchor share differed widely across distances. Comparisons of LIME distances should therefore report these quantities together with fidelity. The analysis should be repeated on more independent flights, with other detectors and in a design that balances size and class.

## REFERENCES

Achanta, R., Shaji, A., Smith, K., Lucchi, A., Fua, P., & Süsstrunk, S. (2012). SLIC superpixels compared to state-of-the-art superpixel methods. IEEE Transactions on Pattern Analysis and Machine Intelligence, 34(11), 2274–2282. https://doi.org/10.1109/TPAMI.2012.120
Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. Journal of the Royal Statistical Society: Series B (Statistical Methodology), 69(3), 369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x
Garreau, D., & von Luxburg, U. (2020). Explaining the explainer: A first theoretical analysis of LIME. In Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics (Proceedings of Machine Learning Research, Vol. 108, pp. 1287–1296). PMLR. https://proceedings.mlr.press/v108/garreau20a.html
Gaudel, R., Galárraga, L., Delaunay, J., Rozé, L., & Bhargava, V. (2022). s-LIME: Reconciling locality and fidelity in linear explanations. In T. Bouadi, E. Fromont, & E. Hüllermeier (Eds.), Advances in Intelligent Data Analysis XX: 20th International Symposium on Intelligent Data Analysis, IDA 2022 (Lecture Notes in Computer Science, Vol. 13205, pp. 102–114). Springer. https://doi.org/10.1007/978-3-031-01333-1_9
Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
Jocher, G., & Qiu, J. (2024). Ultralytics YOLO11 (Version 11.0.0) [Computer software]. Ultralytics. https://docs.ultralytics.com/models/yolo11
Kuroki, M., & Yamasaki, T. (2024). BSED: Baseline Shapley-based explainable detector. IEEE Access, 12, 57959–57973. https://doi.org/10.1109/ACCESS.2024.3391424
Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science, 8(4), 355–362. https://doi.org/10.1177/1948550617697177
Martino, L., Elvira, V., & Louzada, F. (2017). Effective sample size for importance sampling based on discrepancy measures. Signal Processing, 131, 386–401. https://doi.org/10.1016/j.sigpro.2016.08.025
Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. Proceedings of the National Academy of Sciences, 115(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114
Qin, Y., Sloan, P., Santos-Rodriguez, R., Mirmehdi, M., & de Menezes e Silva Filho, T. (2026). LEMON: Local explanations via modality-aware optimization (arXiv:2602.02786). arXiv. https://doi.org/10.48550/arXiv.2602.02786
Ribeiro, M. T. (2016). lime: Explaining the predictions of any machine learning classifier [Computer software]. GitHub. https://github.com/marcotcr/lime
Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 1135–1144). Association for Computing Machinery. https://doi.org/10.1145/2939672.2939778
Sejr, J. H., Schneider-Kamp, P., & Ayoub, N. (2021). Surrogate object detection explainer (SODEx) with YOLOv4 and LIME. Machine Learning and Knowledge Extraction, 3(3), 662–671. https://doi.org/10.3390/make3030033
Tan, Z., Tian, Y., & Li, J. (2023). GLIME: General, stable and local LIME explanation. In Advances in Neural Information Processing Systems (Vol. 36, pp. 36250–36277). Curran Associates. https://doi.org/10.52202/075280-1573
Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 13(4), 600–612. https://doi.org/10.1109/TIP.2003.819861
Zhou, J., Johnston, D. W., & Bent, B. (2026). Det-LIME: Detector-aware, multi-instance local interpretable model-agnostic explanations for automated marine mammal detection. Marine Mammal Science, 42(4), Article e70276. https://doi.org/10.1111/mms.70276
