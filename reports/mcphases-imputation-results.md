# mcPHASES daily self-report imputation

Aggregate-only participant-held-out evaluation; no participant identifiers or per-participant results are emitted.

- Participants: 42
- Daily rows: 5659
- Participant-level folds: 5
- Mask rate: 20%
- Seed: 41; GNN epochs: 35; embedding dimension: 24
- Metrics are first calculated per participant, then summarized as mean ± sample standard deviation across participants.
- Compared methods: training median/mode, within-participant temporal interpolation, temporal-only graph, feature-profile graph, heterogeneous GNN, and GNN without message passing.
- Targets are observed cells masked synthetically; null and absent values are not treated as zeros or scored.
- `phase` is excluded as both predictor and target. No outcome or pregnancy prediction is performed.

## Contiguous Day Block

| Feature | Type | Targets | Participants | Baseline | Metrics |
|---|---|---:|---:|---|---|
| `lh` | continuous | 1084 | 42 | training_median_mode | mae: 3.748 ± 2.525; rmse: 6.888 ± 4.826 |
| `lh` | continuous | 1084 | 42 | within_participant_temporal | mae: 4.174 ± 2.683; rmse: 7.38 ± 4.538 |
| `lh` | continuous | 1084 | 42 | temporal_graph_ablation | mae: 3.659 ± 2.553; rmse: 6.809 ± 4.809 |
| `lh` | continuous | 1084 | 42 | feature_profile_graph | mae: 4.67 ± 3.022; rmse: 7.957 ± 5.136 |
| `lh` | continuous | 1084 | 42 | heterogeneous_gnn | mae: 3.879 ± 2.37; rmse: 6.812 ± 4.662 |
| `lh` | continuous | 1084 | 42 | gnn_without_message_passing | mae: 3.831 ± 2.418; rmse: 6.825 ± 4.714 |
| `estrogen` | continuous | 1084 | 42 | training_median_mode | mae: 76.53 ± 62.55; rmse: 104.5 ± 75.53 |
| `estrogen` | continuous | 1084 | 42 | within_participant_temporal | mae: 70.07 ± 42.49; rmse: 94.3 ± 54.94 |
| `estrogen` | continuous | 1084 | 42 | temporal_graph_ablation | mae: 76.24 ± 61.38; rmse: 103.9 ± 74.02 |
| `estrogen` | continuous | 1084 | 42 | feature_profile_graph | mae: 89.37 ± 64.49; rmse: 117.5 ± 73.78 |
| `estrogen` | continuous | 1084 | 42 | heterogeneous_gnn | mae: 76.33 ± 61.94; rmse: 104.3 ± 75.07 |
| `estrogen` | continuous | 1084 | 42 | gnn_without_message_passing | mae: 76.49 ± 62.58; rmse: 104.4 ± 75.56 |
| `pdg` | continuous | 377 | 20 | training_median_mode | mae: 3.779 ± 3.106; rmse: 5.198 ± 4.247 |
| `pdg` | continuous | 377 | 20 | within_participant_temporal | mae: 4.755 ± 3.605; rmse: 6.128 ± 4.275 |
| `pdg` | continuous | 377 | 20 | temporal_graph_ablation | mae: 3.894 ± 2.79; rmse: 5.099 ± 3.962 |
| `pdg` | continuous | 377 | 20 | feature_profile_graph | mae: 4.517 ± 2.965; rmse: 6.198 ± 4.022 |
| `pdg` | continuous | 377 | 20 | heterogeneous_gnn | mae: 3.899 ± 2.805; rmse: 5.125 ± 3.921 |
| `pdg` | continuous | 377 | 20 | gnn_without_message_passing | mae: 3.844 ± 2.875; rmse: 5.112 ± 4.011 |
| `flow_volume` | ordinal | 669 | 42 | training_median_mode | balanced_accuracy: 0.5325 ± 0.3721; macro_f1: 0.5122 ± 0.387; ordinal_mae: 0.5577 ± 0.648 |
| `flow_volume` | ordinal | 669 | 42 | within_participant_temporal | balanced_accuracy: 0.4242 ± 0.3742; macro_f1: 0.3878 ± 0.3873; ordinal_mae: 0.8981 ± 0.8464 |
| `flow_volume` | ordinal | 669 | 42 | temporal_graph_ablation | balanced_accuracy: 0.5325 ± 0.3721; macro_f1: 0.5122 ± 0.387; ordinal_mae: 0.5577 ± 0.648 |
| `flow_volume` | ordinal | 669 | 42 | feature_profile_graph | balanced_accuracy: 0.4752 ± 0.3441; macro_f1: 0.3345 ± 0.286; ordinal_mae: 0.7507 ± 0.7018 |
| `flow_volume` | ordinal | 669 | 42 | heterogeneous_gnn | balanced_accuracy: 0.5325 ± 0.3721; macro_f1: 0.5122 ± 0.387; ordinal_mae: 0.5577 ± 0.648 |
| `flow_volume` | ordinal | 669 | 42 | gnn_without_message_passing | balanced_accuracy: 0.5325 ± 0.3721; macro_f1: 0.5122 ± 0.387; ordinal_mae: 0.5577 ± 0.648 |
| `appetite` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.3766 ± 0.211; macro_f1: 0.2916 ± 0.2344; ordinal_mae: 0.4898 ± 0.3513 |
| `appetite` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.3896 ± 0.2169; macro_f1: 0.3238 ± 0.2273; ordinal_mae: 0.554 ± 0.3337 |
| `appetite` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3766 ± 0.211; macro_f1: 0.2916 ± 0.2344; ordinal_mae: 0.4898 ± 0.3513 |
| `appetite` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.3415 ± 0.2086; macro_f1: 0.2472 ± 0.1611; ordinal_mae: 0.6203 ± 0.2945 |
| `appetite` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3766 ± 0.211; macro_f1: 0.2916 ± 0.2344; ordinal_mae: 0.4898 ± 0.3513 |
| `appetite` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3766 ± 0.211; macro_f1: 0.2916 ± 0.2344; ordinal_mae: 0.4898 ± 0.3513 |
| `exerciselevel` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.3159 ± 0.1483; macro_f1: 0.1839 ± 0.1584; ordinal_mae: 0.7116 ± 0.2955 |
| `exerciselevel` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.3606 ± 0.1711; macro_f1: 0.2752 ± 0.1772; ordinal_mae: 0.705 ± 0.3652 |
| `exerciselevel` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.332 ± 0.1822; macro_f1: 0.236 ± 0.1919; ordinal_mae: 0.7233 ± 0.2626 |
| `exerciselevel` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.2722 ± 0.1144; macro_f1: 0.1921 ± 0.09069; ordinal_mae: 0.8547 ± 0.2425 |
| `exerciselevel` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2802 ± 0.1154; macro_f1: 0.1531 ± 0.1024; ordinal_mae: 0.7956 ± 0.3513 |
| `exerciselevel` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.304 ± 0.1531; macro_f1: 0.1832 ± 0.1571; ordinal_mae: 0.7057 ± 0.2988 |
| `headaches` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.231 ± 0.2162; macro_f1: 0.1371 ± 0.1983; ordinal_mae: 1.051 ± 0.5759 |
| `headaches` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.4056 ± 0.2808; macro_f1: 0.3547 ± 0.2851; ordinal_mae: 0.7087 ± 0.4953 |
| `headaches` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.231 ± 0.2222; macro_f1: 0.1443 ± 0.1969; ordinal_mae: 1.071 ± 0.572 |
| `headaches` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.3306 ± 0.2328; macro_f1: 0.221 ± 0.2131; ordinal_mae: 1.008 ± 0.6288 |
| `headaches` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2313 ± 0.3036; macro_f1: 0.1942 ± 0.3019; ordinal_mae: 1.393 ± 0.9918 |
| `headaches` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2313 ± 0.3036; macro_f1: 0.1942 ± 0.3019; ordinal_mae: 1.393 ± 0.9918 |
| `cramps` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.2417 ± 0.2831; macro_f1: 0.1645 ± 0.2723; ordinal_mae: 0.9539 ± 0.5604 |
| `cramps` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.4312 ± 0.3081; macro_f1: 0.362 ± 0.3223; ordinal_mae: 0.7635 ± 0.7222 |
| `cramps` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2596 ± 0.2359; macro_f1: 0.1721 ± 0.1343; ordinal_mae: 0.9249 ± 0.5779 |
| `cramps` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.4371 ± 0.3144; macro_f1: 0.3353 ± 0.3107; ordinal_mae: 0.7036 ± 0.579 |
| `cramps` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.325 ± 0.3554; macro_f1: 0.3023 ± 0.3571; ordinal_mae: 0.9003 ± 0.8469 |
| `cramps` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.325 ± 0.3554; macro_f1: 0.3023 ± 0.3571; ordinal_mae: 0.9003 ± 0.8469 |
| `sorebreasts` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.2952 ± 0.3622; macro_f1: 0.2353 ± 0.3661; ordinal_mae: 0.8707 ± 0.6174 |
| `sorebreasts` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.6284 ± 0.3347; macro_f1: 0.5694 ± 0.3749; ordinal_mae: 0.4251 ± 0.4914 |
| `sorebreasts` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3604 ± 0.2816; macro_f1: 0.2725 ± 0.2449; ordinal_mae: 0.8354 ± 0.5783 |
| `sorebreasts` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.5112 ± 0.349; macro_f1: 0.4016 ± 0.3848; ordinal_mae: 0.649 ± 0.5818 |
| `sorebreasts` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3897 ± 0.406; macro_f1: 0.3656 ± 0.4121; ordinal_mae: 0.8321 ± 0.8404 |
| `sorebreasts` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3897 ± 0.406; macro_f1: 0.3656 ± 0.4121; ordinal_mae: 0.8321 ± 0.8404 |
| `fatigue` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.2202 ± 0.138; macro_f1: 0.1107 ± 0.08973; ordinal_mae: 1.217 ± 0.7203 |
| `fatigue` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.3323 ± 0.2353; macro_f1: 0.2689 ± 0.2307; ordinal_mae: 0.8933 ± 0.6505 |
| `fatigue` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1965 ± 0.1422; macro_f1: 0.1175 ± 0.1016; ordinal_mae: 1.236 ± 0.6465 |
| `fatigue` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.2605 ± 0.1757; macro_f1: 0.1789 ± 0.122; ordinal_mae: 1.119 ± 0.6431 |
| `fatigue` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.156 ± 0.1863; macro_f1: 0.0864 ± 0.1616; ordinal_mae: 1.785 ± 1.048 |
| `fatigue` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2202 ± 0.138; macro_f1: 0.1107 ± 0.08973; ordinal_mae: 1.217 ± 0.7203 |
| `sleepissue` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.2381 ± 0.1849; macro_f1: 0.1167 ± 0.1639; ordinal_mae: 1.201 ± 0.6192 |
| `sleepissue` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.3717 ± 0.282; macro_f1: 0.3131 ± 0.3024; ordinal_mae: 0.8342 ± 0.5275 |
| `sleepissue` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.201 ± 0.156; macro_f1: 0.1024 ± 0.1002; ordinal_mae: 1.301 ± 0.6004 |
| `sleepissue` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.2963 ± 0.2254; macro_f1: 0.2005 ± 0.203; ordinal_mae: 1.161 ± 0.6547 |
| `sleepissue` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.1663 ± 0.2783; macro_f1: 0.1214 ± 0.2683; ordinal_mae: 1.907 ± 1.074 |
| `sleepissue` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2163 ± 0.2295; macro_f1: 0.1231 ± 0.2148; ordinal_mae: 1.416 ± 0.9415 |
| `moodswing` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.196 ± 0.1965; macro_f1: 0.1085 ± 0.1773; ordinal_mae: 1.139 ± 0.5677 |
| `moodswing` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.3841 ± 0.2906; macro_f1: 0.3235 ± 0.3065; ordinal_mae: 0.7396 ± 0.5599 |
| `moodswing` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2108 ± 0.1915; macro_f1: 0.1292 ± 0.1741; ordinal_mae: 1.149 ± 0.498 |
| `moodswing` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.3556 ± 0.2682; macro_f1: 0.2659 ± 0.2236; ordinal_mae: 0.9283 ± 0.6437 |
| `moodswing` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2512 ± 0.3464; macro_f1: 0.2141 ± 0.3513; ordinal_mae: 1.514 ± 1.099 |
| `moodswing` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2115 ± 0.3045; macro_f1: 0.167 ± 0.3022; ordinal_mae: 1.489 ± 1.01 |
| `stress` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.2528 ± 0.1322; macro_f1: 0.1322 ± 0.09505; ordinal_mae: 1.175 ± 0.7444 |
| `stress` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.3693 ± 0.2237; macro_f1: 0.2934 ± 0.227; ordinal_mae: 0.8082 ± 0.4602 |
| `stress` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2559 ± 0.1319; macro_f1: 0.1478 ± 0.1028; ordinal_mae: 1.198 ± 0.6886 |
| `stress` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.2749 ± 0.2135; macro_f1: 0.1923 ± 0.2048; ordinal_mae: 1.21 ± 0.7146 |
| `stress` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2528 ± 0.1322; macro_f1: 0.1322 ± 0.09505; ordinal_mae: 1.175 ± 0.7444 |
| `stress` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2528 ± 0.1322; macro_f1: 0.1322 ± 0.09505; ordinal_mae: 1.175 ± 0.7444 |
| `foodcravings` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.1813 ± 0.1441; macro_f1: 0.07232 ± 0.07406; ordinal_mae: 1.299 ± 0.5729 |
| `foodcravings` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.383 ± 0.2954; macro_f1: 0.3259 ± 0.3092; ordinal_mae: 0.8411 ± 0.6148 |
| `foodcravings` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1744 ± 0.1558; macro_f1: 0.1057 ± 0.1032; ordinal_mae: 1.326 ± 0.5654 |
| `foodcravings` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.3157 ± 0.2538; macro_f1: 0.2246 ± 0.2147; ordinal_mae: 1.13 ± 0.6468 |
| `foodcravings` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2817 ± 0.335; macro_f1: 0.2127 ± 0.3476; ordinal_mae: 1.721 ± 1.084 |
| `foodcravings` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2817 ± 0.335; macro_f1: 0.2127 ± 0.3476; ordinal_mae: 1.721 ± 1.084 |
| `indigestion` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.1758 ± 0.2071; macro_f1: 0.1098 ± 0.1939; ordinal_mae: 1.093 ± 0.5747 |
| `indigestion` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.4662 ± 0.3391; macro_f1: 0.4186 ± 0.3604; ordinal_mae: 0.6226 ± 0.5975 |
| `indigestion` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1672 ± 0.1974; macro_f1: 0.1157 ± 0.1854; ordinal_mae: 1.175 ± 0.5563 |
| `indigestion` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.3642 ± 0.3176; macro_f1: 0.3017 ± 0.314; ordinal_mae: 0.9116 ± 0.649 |
| `indigestion` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3048 ± 0.367; macro_f1: 0.2611 ± 0.3801; ordinal_mae: 1.327 ± 1.001 |
| `indigestion` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3048 ± 0.367; macro_f1: 0.2611 ± 0.3801; ordinal_mae: 1.327 ± 1.001 |
| `bloating` | ordinal | 690 | 42 | training_median_mode | balanced_accuracy: 0.2071 ± 0.2158; macro_f1: 0.107 ± 0.1891; ordinal_mae: 1.219 ± 0.5927 |
| `bloating` | ordinal | 690 | 42 | within_participant_temporal | balanced_accuracy: 0.399 ± 0.2931; macro_f1: 0.3452 ± 0.3116; ordinal_mae: 0.7979 ± 0.7424 |
| `bloating` | ordinal | 690 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2252 ± 0.2304; macro_f1: 0.1348 ± 0.1845; ordinal_mae: 1.237 ± 0.5381 |
| `bloating` | ordinal | 690 | 42 | feature_profile_graph | balanced_accuracy: 0.3174 ± 0.2742; macro_f1: 0.2425 ± 0.2506; ordinal_mae: 1.031 ± 0.6071 |
| `bloating` | ordinal | 690 | 42 | heterogeneous_gnn | balanced_accuracy: 0.248 ± 0.3235; macro_f1: 0.2064 ± 0.3277; ordinal_mae: 1.529 ± 1.039 |
| `bloating` | ordinal | 690 | 42 | gnn_without_message_passing | balanced_accuracy: 0.248 ± 0.3235; macro_f1: 0.2064 ± 0.3277; ordinal_mae: 1.529 ± 1.039 |
| `flow_color` | categorical | 669 | 42 | training_median_mode | balanced_accuracy: 0.5643 ± 0.3374; macro_f1: 0.5337 ± 0.3579 |
| `flow_color` | categorical | 669 | 42 | within_participant_temporal | balanced_accuracy: 0.5717 ± 0.3061; macro_f1: 0.4942 ± 0.3281 |
| `flow_color` | categorical | 669 | 42 | temporal_graph_ablation | balanced_accuracy: 0.5643 ± 0.3374; macro_f1: 0.5337 ± 0.3579 |
| `flow_color` | categorical | 669 | 42 | feature_profile_graph | balanced_accuracy: 0.5189 ± 0.3164; macro_f1: 0.3914 ± 0.2855 |
| `flow_color` | categorical | 669 | 42 | heterogeneous_gnn | balanced_accuracy: 0.5643 ± 0.3374; macro_f1: 0.5337 ± 0.3579 |
| `flow_color` | categorical | 669 | 42 | gnn_without_message_passing | balanced_accuracy: 0.5643 ± 0.3374; macro_f1: 0.5337 ± 0.3579 |

Targets hidden for scoring by feature: `appetite` 690, `bloating` 690, `cramps` 690, `estrogen` 1084, `exerciselevel` 690, `fatigue` 690, `flow_color` 669, `flow_volume` 669, `foodcravings` 690, `headaches` 690, `indigestion` 690, `lh` 1084, `moodswing` 690, `pdg` 377, `sleepissue` 690, `sorebreasts` 690, `stress` 690

## Random Cell

| Feature | Type | Targets | Participants | Baseline | Metrics |
|---|---|---:|---:|---|---|
| `lh` | continuous | 1067 | 42 | training_median_mode | mae: 3.394 ± 1.732; rmse: 6.057 ± 4.208 |
| `lh` | continuous | 1067 | 42 | within_participant_temporal | mae: 3.023 ± 1.729; rmse: 5.341 ± 3.792 |
| `lh` | continuous | 1067 | 42 | temporal_graph_ablation | mae: 3.282 ± 1.77; rmse: 5.909 ± 4.201 |
| `lh` | continuous | 1067 | 42 | feature_profile_graph | mae: 3.977 ± 2.001; rmse: 6.753 ± 4.32 |
| `lh` | continuous | 1067 | 42 | heterogeneous_gnn | mae: 3.327 ± 1.781; rmse: 5.868 ± 4.137 |
| `lh` | continuous | 1067 | 42 | gnn_without_message_passing | mae: 3.497 ± 1.618; rmse: 6.048 ± 4.071 |
| `estrogen` | continuous | 1096 | 42 | training_median_mode | mae: 69.83 ± 41.9; rmse: 97.27 ± 58.1 |
| `estrogen` | continuous | 1096 | 42 | within_participant_temporal | mae: 55.87 ± 27.35; rmse: 79.75 ± 39.6 |
| `estrogen` | continuous | 1096 | 42 | temporal_graph_ablation | mae: 70.34 ± 39.58; rmse: 97.33 ± 55.79 |
| `estrogen` | continuous | 1096 | 42 | feature_profile_graph | mae: 78.86 ± 41.99; rmse: 106.3 ± 55.42 |
| `estrogen` | continuous | 1096 | 42 | heterogeneous_gnn | mae: 67.9 ± 40.63; rmse: 94.2 ± 56.16 |
| `estrogen` | continuous | 1096 | 42 | gnn_without_message_passing | mae: 69.76 ± 41.79; rmse: 97.25 ± 58.01 |
| `pdg` | continuous | 355 | 20 | training_median_mode | mae: 4.768 ± 2.071; rmse: 7.217 ± 3.09 |
| `pdg` | continuous | 355 | 20 | within_participant_temporal | mae: 3.296 ± 1.272; rmse: 5.09 ± 1.813 |
| `pdg` | continuous | 355 | 20 | temporal_graph_ablation | mae: 4.738 ± 1.842; rmse: 6.955 ± 2.962 |
| `pdg` | continuous | 355 | 20 | feature_profile_graph | mae: 5.188 ± 2.193; rmse: 7.495 ± 3.114 |
| `pdg` | continuous | 355 | 20 | heterogeneous_gnn | mae: 4.376 ± 1.714; rmse: 6.329 ± 2.454 |
| `pdg` | continuous | 355 | 20 | gnn_without_message_passing | mae: 4.704 ± 1.862; rmse: 6.962 ± 2.925 |
| `flow_volume` | ordinal | 596 | 42 | training_median_mode | balanced_accuracy: 0.3516 ± 0.2176; macro_f1: 0.3175 ± 0.2238; ordinal_mae: 0.8047 ± 0.6878 |
| `flow_volume` | ordinal | 596 | 42 | within_participant_temporal | balanced_accuracy: 0.5952 ± 0.2465; macro_f1: 0.4675 ± 0.2431; ordinal_mae: 0.3166 ± 0.305 |
| `flow_volume` | ordinal | 596 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3516 ± 0.2176; macro_f1: 0.3175 ± 0.2238; ordinal_mae: 0.8047 ± 0.6878 |
| `flow_volume` | ordinal | 596 | 42 | feature_profile_graph | balanced_accuracy: 0.3228 ± 0.2012; macro_f1: 0.2264 ± 0.1198; ordinal_mae: 0.9638 ± 0.6787 |
| `flow_volume` | ordinal | 596 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3516 ± 0.2176; macro_f1: 0.3171 ± 0.2241; ordinal_mae: 0.7945 ± 0.6704 |
| `flow_volume` | ordinal | 596 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3516 ± 0.2176; macro_f1: 0.3175 ± 0.2238; ordinal_mae: 0.8047 ± 0.6878 |
| `appetite` | ordinal | 695 | 42 | training_median_mode | balanced_accuracy: 0.3492 ± 0.1837; macro_f1: 0.2515 ± 0.2141; ordinal_mae: 0.5599 ± 0.3171 |
| `appetite` | ordinal | 695 | 42 | within_participant_temporal | balanced_accuracy: 0.4567 ± 0.1901; macro_f1: 0.3779 ± 0.1578; ordinal_mae: 0.5055 ± 0.2409 |
| `appetite` | ordinal | 695 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3492 ± 0.1837; macro_f1: 0.2515 ± 0.2141; ordinal_mae: 0.5599 ± 0.3171 |
| `appetite` | ordinal | 695 | 42 | feature_profile_graph | balanced_accuracy: 0.3209 ± 0.1902; macro_f1: 0.2256 ± 0.1586; ordinal_mae: 0.7143 ± 0.2926 |
| `appetite` | ordinal | 695 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3492 ± 0.1837; macro_f1: 0.2515 ± 0.2141; ordinal_mae: 0.5599 ± 0.3171 |
| `appetite` | ordinal | 695 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3492 ± 0.1837; macro_f1: 0.2515 ± 0.2141; ordinal_mae: 0.5599 ± 0.3171 |
| `exerciselevel` | ordinal | 655 | 42 | training_median_mode | balanced_accuracy: 0.2933 ± 0.09774; macro_f1: 0.1479 ± 0.08087; ordinal_mae: 0.7868 ± 0.2774 |
| `exerciselevel` | ordinal | 655 | 42 | within_participant_temporal | balanced_accuracy: 0.3493 ± 0.1978; macro_f1: 0.3002 ± 0.1865; ordinal_mae: 0.6919 ± 0.2847 |
| `exerciselevel` | ordinal | 655 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2884 ± 0.1162; macro_f1: 0.2025 ± 0.1033; ordinal_mae: 0.8226 ± 0.255 |
| `exerciselevel` | ordinal | 655 | 42 | feature_profile_graph | balanced_accuracy: 0.2649 ± 0.1394; macro_f1: 0.1954 ± 0.1127; ordinal_mae: 0.9099 ± 0.2774 |
| `exerciselevel` | ordinal | 655 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2861 ± 0.1256; macro_f1: 0.1737 ± 0.1046; ordinal_mae: 0.7976 ± 0.2928 |
| `exerciselevel` | ordinal | 655 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2933 ± 0.09774; macro_f1: 0.1488 ± 0.08333; ordinal_mae: 0.7923 ± 0.288 |
| `headaches` | ordinal | 652 | 42 | training_median_mode | balanced_accuracy: 0.2472 ± 0.2063; macro_f1: 0.1372 ± 0.2021; ordinal_mae: 1.102 ± 0.603 |
| `headaches` | ordinal | 652 | 42 | within_participant_temporal | balanced_accuracy: 0.464 ± 0.2295; macro_f1: 0.3911 ± 0.2161; ordinal_mae: 0.6656 ± 0.4444 |
| `headaches` | ordinal | 652 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2403 ± 0.2052; macro_f1: 0.1297 ± 0.1594; ordinal_mae: 1.123 ± 0.5936 |
| `headaches` | ordinal | 652 | 42 | feature_profile_graph | balanced_accuracy: 0.2729 ± 0.2298; macro_f1: 0.2069 ± 0.1998; ordinal_mae: 1.102 ± 0.6822 |
| `headaches` | ordinal | 652 | 42 | heterogeneous_gnn | balanced_accuracy: 0.215 ± 0.2015; macro_f1: 0.1523 ± 0.1621; ordinal_mae: 1.363 ± 0.8424 |
| `headaches` | ordinal | 652 | 42 | gnn_without_message_passing | balanced_accuracy: 0.1929 ± 0.2135; macro_f1: 0.147 ± 0.2118; ordinal_mae: 1.445 ± 0.9495 |
| `cramps` | ordinal | 621 | 42 | training_median_mode | balanced_accuracy: 0.2563 ± 0.2596; macro_f1: 0.156 ± 0.2639; ordinal_mae: 1.008 ± 0.5595 |
| `cramps` | ordinal | 621 | 42 | within_participant_temporal | balanced_accuracy: 0.5183 ± 0.2262; macro_f1: 0.3947 ± 0.2156; ordinal_mae: 0.4793 ± 0.3217 |
| `cramps` | ordinal | 621 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2475 ± 0.2109; macro_f1: 0.1772 ± 0.1699; ordinal_mae: 0.988 ± 0.5415 |
| `cramps` | ordinal | 621 | 42 | feature_profile_graph | balanced_accuracy: 0.3654 ± 0.2514; macro_f1: 0.262 ± 0.2495; ordinal_mae: 0.8267 ± 0.503 |
| `cramps` | ordinal | 621 | 42 | heterogeneous_gnn | balanced_accuracy: 0.253 ± 0.2095; macro_f1: 0.2027 ± 0.1978; ordinal_mae: 0.9694 ± 0.7979 |
| `cramps` | ordinal | 621 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2476 ± 0.2149; macro_f1: 0.203 ± 0.2092; ordinal_mae: 0.9894 ± 0.8083 |
| `sorebreasts` | ordinal | 677 | 42 | training_median_mode | balanced_accuracy: 0.1996 ± 0.2273; macro_f1: 0.1264 ± 0.1993; ordinal_mae: 0.9885 ± 0.5132 |
| `sorebreasts` | ordinal | 677 | 42 | within_participant_temporal | balanced_accuracy: 0.6003 ± 0.2673; macro_f1: 0.5132 ± 0.2682; ordinal_mae: 0.2723 ± 0.2926 |
| `sorebreasts` | ordinal | 677 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2857 ± 0.2194; macro_f1: 0.2275 ± 0.1768; ordinal_mae: 0.8796 ± 0.5198 |
| `sorebreasts` | ordinal | 677 | 42 | feature_profile_graph | balanced_accuracy: 0.4085 ± 0.2542; macro_f1: 0.3129 ± 0.2563; ordinal_mae: 0.6814 ± 0.577 |
| `sorebreasts` | ordinal | 677 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2942 ± 0.2687; macro_f1: 0.2495 ± 0.2563; ordinal_mae: 0.8841 ± 0.8057 |
| `sorebreasts` | ordinal | 677 | 42 | gnn_without_message_passing | balanced_accuracy: 0.298 ± 0.2764; macro_f1: 0.2623 ± 0.2811; ordinal_mae: 0.8844 ± 0.8183 |
| `fatigue` | ordinal | 692 | 42 | training_median_mode | balanced_accuracy: 0.2353 ± 0.1066; macro_f1: 0.1052 ± 0.08784; ordinal_mae: 1.242 ± 0.6098 |
| `fatigue` | ordinal | 692 | 42 | within_participant_temporal | balanced_accuracy: 0.3854 ± 0.1996; macro_f1: 0.3178 ± 0.1691; ordinal_mae: 0.7993 ± 0.4345 |
| `fatigue` | ordinal | 692 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2197 ± 0.1331; macro_f1: 0.1251 ± 0.09732; ordinal_mae: 1.275 ± 0.5591 |
| `fatigue` | ordinal | 692 | 42 | feature_profile_graph | balanced_accuracy: 0.224 ± 0.108; macro_f1: 0.1643 ± 0.08981; ordinal_mae: 1.164 ± 0.5663 |
| `fatigue` | ordinal | 692 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2438 ± 0.09954; macro_f1: 0.1146 ± 0.09046; ordinal_mae: 1.202 ± 0.5649 |
| `fatigue` | ordinal | 692 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2353 ± 0.1066; macro_f1: 0.1052 ± 0.08784; ordinal_mae: 1.242 ± 0.6098 |
| `sleepissue` | ordinal | 649 | 42 | training_median_mode | balanced_accuracy: 0.2012 ± 0.1345; macro_f1: 0.08571 ± 0.07876; ordinal_mae: 1.192 ± 0.5744 |
| `sleepissue` | ordinal | 649 | 42 | within_participant_temporal | balanced_accuracy: 0.3647 ± 0.1988; macro_f1: 0.2991 ± 0.1564; ordinal_mae: 0.714 ± 0.35 |
| `sleepissue` | ordinal | 649 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1738 ± 0.146; macro_f1: 0.08853 ± 0.09558; ordinal_mae: 1.278 ± 0.553 |
| `sleepissue` | ordinal | 649 | 42 | feature_profile_graph | balanced_accuracy: 0.2497 ± 0.1841; macro_f1: 0.1839 ± 0.1621; ordinal_mae: 1.097 ± 0.5576 |
| `sleepissue` | ordinal | 649 | 42 | heterogeneous_gnn | balanced_accuracy: 0.222 ± 0.1725; macro_f1: 0.1385 ± 0.1756; ordinal_mae: 1.331 ± 0.6419 |
| `sleepissue` | ordinal | 649 | 42 | gnn_without_message_passing | balanced_accuracy: 0.1885 ± 0.189; macro_f1: 0.09177 ± 0.162; ordinal_mae: 1.415 ± 0.8834 |
| `moodswing` | ordinal | 676 | 42 | training_median_mode | balanced_accuracy: 0.2175 ± 0.2054; macro_f1: 0.1151 ± 0.1796; ordinal_mae: 1.154 ± 0.5653 |
| `moodswing` | ordinal | 676 | 42 | within_participant_temporal | balanced_accuracy: 0.4719 ± 0.2352; macro_f1: 0.3877 ± 0.2343; ordinal_mae: 0.5317 ± 0.3122 |
| `moodswing` | ordinal | 676 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1963 ± 0.189; macro_f1: 0.1132 ± 0.1254; ordinal_mae: 1.208 ± 0.4955 |
| `moodswing` | ordinal | 676 | 42 | feature_profile_graph | balanced_accuracy: 0.3401 ± 0.2723; macro_f1: 0.2494 ± 0.2323; ordinal_mae: 0.9274 ± 0.6008 |
| `moodswing` | ordinal | 676 | 42 | heterogeneous_gnn | balanced_accuracy: 0.235 ± 0.2363; macro_f1: 0.1684 ± 0.2011; ordinal_mae: 1.336 ± 0.8039 |
| `moodswing` | ordinal | 676 | 42 | gnn_without_message_passing | balanced_accuracy: 0.1742 ± 0.2445; macro_f1: 0.1287 ± 0.2389; ordinal_mae: 1.53 ± 0.9383 |
| `stress` | ordinal | 678 | 42 | training_median_mode | balanced_accuracy: 0.2242 ± 0.1188; macro_f1: 0.1185 ± 0.102; ordinal_mae: 1.165 ± 0.7059 |
| `stress` | ordinal | 678 | 42 | within_participant_temporal | balanced_accuracy: 0.389 ± 0.1718; macro_f1: 0.3368 ± 0.1664; ordinal_mae: 0.719 ± 0.3593 |
| `stress` | ordinal | 678 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2249 ± 0.126; macro_f1: 0.1334 ± 0.08856; ordinal_mae: 1.171 ± 0.6363 |
| `stress` | ordinal | 678 | 42 | feature_profile_graph | balanced_accuracy: 0.2639 ± 0.1527; macro_f1: 0.1872 ± 0.1478; ordinal_mae: 1.199 ± 0.5716 |
| `stress` | ordinal | 678 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2236 ± 0.119; macro_f1: 0.1185 ± 0.102; ordinal_mae: 1.164 ± 0.706 |
| `stress` | ordinal | 678 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2242 ± 0.1188; macro_f1: 0.1185 ± 0.102; ordinal_mae: 1.165 ± 0.7059 |
| `foodcravings` | ordinal | 678 | 42 | training_median_mode | balanced_accuracy: 0.1734 ± 0.1338; macro_f1: 0.07673 ± 0.08012; ordinal_mae: 1.293 ± 0.5389 |
| `foodcravings` | ordinal | 678 | 42 | within_participant_temporal | balanced_accuracy: 0.4071 ± 0.2055; macro_f1: 0.3389 ± 0.1747; ordinal_mae: 0.7392 ± 0.4511 |
| `foodcravings` | ordinal | 678 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1513 ± 0.1314; macro_f1: 0.09425 ± 0.09365; ordinal_mae: 1.37 ± 0.5332 |
| `foodcravings` | ordinal | 678 | 42 | feature_profile_graph | balanced_accuracy: 0.2386 ± 0.1808; macro_f1: 0.1611 ± 0.1172; ordinal_mae: 1.249 ± 0.5967 |
| `foodcravings` | ordinal | 678 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2294 ± 0.1657; macro_f1: 0.1378 ± 0.113; ordinal_mae: 1.487 ± 0.7052 |
| `foodcravings` | ordinal | 678 | 42 | gnn_without_message_passing | balanced_accuracy: 0.1933 ± 0.2065; macro_f1: 0.125 ± 0.1967; ordinal_mae: 1.884 ± 1.038 |
| `indigestion` | ordinal | 672 | 42 | training_median_mode | balanced_accuracy: 0.2202 ± 0.238; macro_f1: 0.1276 ± 0.2375; ordinal_mae: 1.17 ± 0.648 |
| `indigestion` | ordinal | 672 | 42 | within_participant_temporal | balanced_accuracy: 0.4958 ± 0.2539; macro_f1: 0.4334 ± 0.2492; ordinal_mae: 0.5137 ± 0.3779 |
| `indigestion` | ordinal | 672 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1946 ± 0.2318; macro_f1: 0.1255 ± 0.1973; ordinal_mae: 1.207 ± 0.6253 |
| `indigestion` | ordinal | 672 | 42 | feature_profile_graph | balanced_accuracy: 0.3418 ± 0.2684; macro_f1: 0.2576 ± 0.2532; ordinal_mae: 1.005 ± 0.7499 |
| `indigestion` | ordinal | 672 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2345 ± 0.2509; macro_f1: 0.181 ± 0.2283; ordinal_mae: 1.4 ± 0.9173 |
| `indigestion` | ordinal | 672 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2302 ± 0.2512; macro_f1: 0.1784 ± 0.25; ordinal_mae: 1.474 ± 0.9936 |
| `bloating` | ordinal | 642 | 42 | training_median_mode | balanced_accuracy: 0.225 ± 0.2362; macro_f1: 0.1098 ± 0.2229; ordinal_mae: 1.308 ± 0.6135 |
| `bloating` | ordinal | 642 | 42 | within_participant_temporal | balanced_accuracy: 0.4024 ± 0.1712; macro_f1: 0.3214 ± 0.1581; ordinal_mae: 0.6405 ± 0.3486 |
| `bloating` | ordinal | 642 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2181 ± 0.209; macro_f1: 0.1069 ± 0.1188; ordinal_mae: 1.266 ± 0.5181 |
| `bloating` | ordinal | 642 | 42 | feature_profile_graph | balanced_accuracy: 0.3303 ± 0.1928; macro_f1: 0.2403 ± 0.1802; ordinal_mae: 1.019 ± 0.58 |
| `bloating` | ordinal | 642 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2098 ± 0.1597; macro_f1: 0.1568 ± 0.1445; ordinal_mae: 1.402 ± 0.8502 |
| `bloating` | ordinal | 642 | 42 | gnn_without_message_passing | balanced_accuracy: 0.1885 ± 0.1731; macro_f1: 0.1374 ± 0.1598; ordinal_mae: 1.548 ± 0.9979 |
| `flow_color` | categorical | 643 | 42 | training_median_mode | balanced_accuracy: 0.3984 ± 0.198; macro_f1: 0.3613 ± 0.2013 |
| `flow_color` | categorical | 643 | 42 | within_participant_temporal | balanced_accuracy: 0.733 ± 0.2432; macro_f1: 0.6521 ± 0.2628 |
| `flow_color` | categorical | 643 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3984 ± 0.198; macro_f1: 0.3613 ± 0.2013 |
| `flow_color` | categorical | 643 | 42 | feature_profile_graph | balanced_accuracy: 0.3681 ± 0.1859; macro_f1: 0.3123 ± 0.1557 |
| `flow_color` | categorical | 643 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3974 ± 0.1976; macro_f1: 0.361 ± 0.2011 |
| `flow_color` | categorical | 643 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3984 ± 0.198; macro_f1: 0.3613 ± 0.2013 |

Targets hidden for scoring by feature: `appetite` 695, `bloating` 642, `cramps` 621, `estrogen` 1096, `exerciselevel` 655, `fatigue` 692, `flow_color` 643, `flow_volume` 596, `foodcravings` 678, `headaches` 652, `indigestion` 672, `lh` 1067, `moodswing` 676, `pdg` 355, `sleepissue` 649, `sorebreasts` 677, `stress` 678

## Random Day

| Feature | Type | Targets | Participants | Baseline | Metrics |
|---|---|---:|---:|---|---|
| `lh` | continuous | 1044 | 42 | training_median_mode | mae: 3.557 ± 2.285; rmse: 6.261 ± 4.486 |
| `lh` | continuous | 1044 | 42 | within_participant_temporal | mae: 2.975 ± 1.799; rmse: 5.47 ± 3.792 |
| `lh` | continuous | 1044 | 42 | temporal_graph_ablation | mae: 3.538 ± 2.373; rmse: 6.194 ± 4.504 |
| `lh` | continuous | 1044 | 42 | feature_profile_graph | mae: 4.147 ± 2.296; rmse: 6.979 ± 4.301 |
| `lh` | continuous | 1044 | 42 | heterogeneous_gnn | mae: 3.705 ± 2.023; rmse: 6.26 ± 4.246 |
| `lh` | continuous | 1044 | 42 | gnn_without_message_passing | mae: 3.657 ± 2.093; rmse: 6.255 ± 4.311 |
| `estrogen` | continuous | 1044 | 42 | training_median_mode | mae: 68.78 ± 44.55; rmse: 95.93 ± 58.46 |
| `estrogen` | continuous | 1044 | 42 | within_participant_temporal | mae: 53.29 ± 23.76; rmse: 76.67 ± 36.36 |
| `estrogen` | continuous | 1044 | 42 | temporal_graph_ablation | mae: 70.59 ± 42.77; rmse: 96.98 ± 55.78 |
| `estrogen` | continuous | 1044 | 42 | feature_profile_graph | mae: 83.06 ± 45.1; rmse: 112.5 ± 55.52 |
| `estrogen` | continuous | 1044 | 42 | heterogeneous_gnn | mae: 68.61 ± 43.86; rmse: 95.87 ± 57.92 |
| `estrogen` | continuous | 1044 | 42 | gnn_without_message_passing | mae: 68.69 ± 44.52; rmse: 95.83 ± 58.42 |
| `pdg` | continuous | 356 | 20 | training_median_mode | mae: 5.703 ± 3.948; rmse: 8.144 ± 4.748 |
| `pdg` | continuous | 356 | 20 | within_participant_temporal | mae: 3.997 ± 2.718; rmse: 5.617 ± 3.181 |
| `pdg` | continuous | 356 | 20 | temporal_graph_ablation | mae: 6.033 ± 3.532; rmse: 8.224 ± 4.402 |
| `pdg` | continuous | 356 | 20 | feature_profile_graph | mae: 6.453 ± 4.043; rmse: 8.788 ± 4.711 |
| `pdg` | continuous | 356 | 20 | heterogeneous_gnn | mae: 5.693 ± 3.555; rmse: 7.859 ± 4.434 |
| `pdg` | continuous | 356 | 20 | gnn_without_message_passing | mae: 5.685 ± 3.669; rmse: 7.912 ± 4.53 |
| `flow_volume` | ordinal | 627 | 42 | training_median_mode | balanced_accuracy: 0.3496 ± 0.1965; macro_f1: 0.3166 ± 0.2004; ordinal_mae: 0.675 ± 0.6127 |
| `flow_volume` | ordinal | 627 | 42 | within_participant_temporal | balanced_accuracy: 0.5347 ± 0.2417; macro_f1: 0.4156 ± 0.2425; ordinal_mae: 0.3487 ± 0.3036 |
| `flow_volume` | ordinal | 627 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3496 ± 0.1965; macro_f1: 0.3166 ± 0.2004; ordinal_mae: 0.675 ± 0.6127 |
| `flow_volume` | ordinal | 627 | 42 | feature_profile_graph | balanced_accuracy: 0.3227 ± 0.178; macro_f1: 0.2575 ± 0.1745; ordinal_mae: 0.8622 ± 0.5292 |
| `flow_volume` | ordinal | 627 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3496 ± 0.1965; macro_f1: 0.3166 ± 0.2004; ordinal_mae: 0.675 ± 0.6127 |
| `flow_volume` | ordinal | 627 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3496 ± 0.1965; macro_f1: 0.3166 ± 0.2004; ordinal_mae: 0.675 ± 0.6127 |
| `appetite` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.331 ± 0.1456; macro_f1: 0.23 ± 0.1709; ordinal_mae: 0.5718 ± 0.3146 |
| `appetite` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.4918 ± 0.1919; macro_f1: 0.4257 ± 0.1625; ordinal_mae: 0.4756 ± 0.2251 |
| `appetite` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.331 ± 0.1456; macro_f1: 0.23 ± 0.1709; ordinal_mae: 0.5718 ± 0.3146 |
| `appetite` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.2931 ± 0.1364; macro_f1: 0.2222 ± 0.1289; ordinal_mae: 0.7232 ± 0.2666 |
| `appetite` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.331 ± 0.1456; macro_f1: 0.23 ± 0.1709; ordinal_mae: 0.5718 ± 0.3146 |
| `appetite` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.331 ± 0.1456; macro_f1: 0.23 ± 0.1709; ordinal_mae: 0.5718 ± 0.3146 |
| `exerciselevel` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.2786 ± 0.09845; macro_f1: 0.1413 ± 0.08173; ordinal_mae: 0.7761 ± 0.2195 |
| `exerciselevel` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.3553 ± 0.1769; macro_f1: 0.3189 ± 0.1697; ordinal_mae: 0.7227 ± 0.2646 |
| `exerciselevel` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2776 ± 0.1049; macro_f1: 0.2085 ± 0.1028; ordinal_mae: 0.7808 ± 0.2095 |
| `exerciselevel` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.294 ± 0.1776; macro_f1: 0.2108 ± 0.1354; ordinal_mae: 0.9032 ± 0.2496 |
| `exerciselevel` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2905 ± 0.09408; macro_f1: 0.1557 ± 0.09676; ordinal_mae: 0.7873 ± 0.2598 |
| `exerciselevel` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2786 ± 0.09845; macro_f1: 0.1497 ± 0.1012; ordinal_mae: 0.7719 ± 0.2582 |
| `headaches` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.2238 ± 0.2362; macro_f1: 0.1432 ± 0.2307; ordinal_mae: 1.104 ± 0.661 |
| `headaches` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.4598 ± 0.2398; macro_f1: 0.3782 ± 0.2483; ordinal_mae: 0.6367 ± 0.3746 |
| `headaches` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2156 ± 0.2372; macro_f1: 0.1502 ± 0.2275; ordinal_mae: 1.136 ± 0.6456 |
| `headaches` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.2992 ± 0.2211; macro_f1: 0.1933 ± 0.1335; ordinal_mae: 1.083 ± 0.7206 |
| `headaches` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2071 ± 0.2514; macro_f1: 0.1643 ± 0.2486; ordinal_mae: 1.449 ± 0.9567 |
| `headaches` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2071 ± 0.2514; macro_f1: 0.1643 ± 0.2486; ordinal_mae: 1.449 ± 0.9567 |
| `cramps` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.1976 ± 0.2134; macro_f1: 0.116 ± 0.2011; ordinal_mae: 1.074 ± 0.5315 |
| `cramps` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.4713 ± 0.1817; macro_f1: 0.3767 ± 0.1775; ordinal_mae: 0.4681 ± 0.2952 |
| `cramps` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1996 ± 0.1575; macro_f1: 0.1317 ± 0.08982; ordinal_mae: 1.076 ± 0.4856 |
| `cramps` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.336 ± 0.1952; macro_f1: 0.2351 ± 0.1825; ordinal_mae: 0.8525 ± 0.4885 |
| `cramps` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2286 ± 0.1927; macro_f1: 0.1912 ± 0.1841; ordinal_mae: 1.031 ± 0.7575 |
| `cramps` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2286 ± 0.1927; macro_f1: 0.1912 ± 0.1841; ordinal_mae: 1.031 ± 0.7575 |
| `sorebreasts` | ordinal | 659 | 42 | training_median_mode | balanced_accuracy: 0.2115 ± 0.2549; macro_f1: 0.145 ± 0.24; ordinal_mae: 0.9422 ± 0.5102 |
| `sorebreasts` | ordinal | 659 | 42 | within_participant_temporal | balanced_accuracy: 0.6351 ± 0.2797; macro_f1: 0.5425 ± 0.2743; ordinal_mae: 0.2939 ± 0.2868 |
| `sorebreasts` | ordinal | 659 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2919 ± 0.2145; macro_f1: 0.2068 ± 0.1382; ordinal_mae: 0.8967 ± 0.4509 |
| `sorebreasts` | ordinal | 659 | 42 | feature_profile_graph | balanced_accuracy: 0.4689 ± 0.3067; macro_f1: 0.3724 ± 0.3184; ordinal_mae: 0.6085 ± 0.5271 |
| `sorebreasts` | ordinal | 659 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3476 ± 0.3252; macro_f1: 0.2981 ± 0.3367; ordinal_mae: 0.8458 ± 0.7536 |
| `sorebreasts` | ordinal | 659 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3476 ± 0.3252; macro_f1: 0.2981 ± 0.3367; ordinal_mae: 0.8458 ± 0.7536 |
| `fatigue` | ordinal | 659 | 42 | training_median_mode | balanced_accuracy: 0.225 ± 0.1059; macro_f1: 0.105 ± 0.07292; ordinal_mae: 1.211 ± 0.6477 |
| `fatigue` | ordinal | 659 | 42 | within_participant_temporal | balanced_accuracy: 0.3283 ± 0.1313; macro_f1: 0.2752 ± 0.1313; ordinal_mae: 0.7998 ± 0.3982 |
| `fatigue` | ordinal | 659 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2222 ± 0.1429; macro_f1: 0.1253 ± 0.1021; ordinal_mae: 1.29 ± 0.5763 |
| `fatigue` | ordinal | 659 | 42 | feature_profile_graph | balanced_accuracy: 0.3114 ± 0.1181; macro_f1: 0.2282 ± 0.1086; ordinal_mae: 1.068 ± 0.4726 |
| `fatigue` | ordinal | 659 | 42 | heterogeneous_gnn | balanced_accuracy: 0.1575 ± 0.125; macro_f1: 0.07387 ± 0.085; ordinal_mae: 1.814 ± 1.074 |
| `fatigue` | ordinal | 659 | 42 | gnn_without_message_passing | balanced_accuracy: 0.225 ± 0.1059; macro_f1: 0.105 ± 0.07292; ordinal_mae: 1.211 ± 0.6477 |
| `sleepissue` | ordinal | 659 | 42 | training_median_mode | balanced_accuracy: 0.2163 ± 0.13; macro_f1: 0.08673 ± 0.06938; ordinal_mae: 1.21 ± 0.5258 |
| `sleepissue` | ordinal | 659 | 42 | within_participant_temporal | balanced_accuracy: 0.3906 ± 0.1897; macro_f1: 0.3244 ± 0.1795; ordinal_mae: 0.7075 ± 0.3083 |
| `sleepissue` | ordinal | 659 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1866 ± 0.1301; macro_f1: 0.1093 ± 0.09882; ordinal_mae: 1.273 ± 0.5046 |
| `sleepissue` | ordinal | 659 | 42 | feature_profile_graph | balanced_accuracy: 0.2753 ± 0.1771; macro_f1: 0.1889 ± 0.1253; ordinal_mae: 1.151 ± 0.5557 |
| `sleepissue` | ordinal | 659 | 42 | heterogeneous_gnn | balanced_accuracy: 0.1417 ± 0.1563; macro_f1: 0.07287 ± 0.1136; ordinal_mae: 1.859 ± 0.9833 |
| `sleepissue` | ordinal | 659 | 42 | gnn_without_message_passing | balanced_accuracy: 0.1877 ± 0.14; macro_f1: 0.07721 ± 0.0872; ordinal_mae: 1.431 ± 0.7925 |
| `moodswing` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.1984 ± 0.2044; macro_f1: 0.1056 ± 0.1769; ordinal_mae: 1.158 ± 0.5473 |
| `moodswing` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.4664 ± 0.2399; macro_f1: 0.3862 ± 0.2234; ordinal_mae: 0.5855 ± 0.3503 |
| `moodswing` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1902 ± 0.1934; macro_f1: 0.1064 ± 0.1295; ordinal_mae: 1.196 ± 0.4884 |
| `moodswing` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.3393 ± 0.2066; macro_f1: 0.2536 ± 0.1786; ordinal_mae: 0.9252 ± 0.6536 |
| `moodswing` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2464 ± 0.2999; macro_f1: 0.1973 ± 0.3061; ordinal_mae: 1.489 ± 1.025 |
| `moodswing` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2067 ± 0.2496; macro_f1: 0.1382 ± 0.2432; ordinal_mae: 1.506 ± 0.9248 |
| `stress` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.2333 ± 0.1318; macro_f1: 0.1216 ± 0.09204; ordinal_mae: 1.174 ± 0.7082 |
| `stress` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.3742 ± 0.2011; macro_f1: 0.3147 ± 0.2061; ordinal_mae: 0.7913 ± 0.4299 |
| `stress` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2105 ± 0.1223; macro_f1: 0.1181 ± 0.08422; ordinal_mae: 1.198 ± 0.6381 |
| `stress` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.2495 ± 0.1606; macro_f1: 0.1716 ± 0.1247; ordinal_mae: 1.3 ± 0.717 |
| `stress` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2333 ± 0.1318; macro_f1: 0.1216 ± 0.09204; ordinal_mae: 1.174 ± 0.7082 |
| `stress` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2333 ± 0.1318; macro_f1: 0.1216 ± 0.09204; ordinal_mae: 1.174 ± 0.7082 |
| `foodcravings` | ordinal | 659 | 42 | training_median_mode | balanced_accuracy: 0.1746 ± 0.1397; macro_f1: 0.06966 ± 0.07904; ordinal_mae: 1.338 ± 0.5297 |
| `foodcravings` | ordinal | 659 | 42 | within_participant_temporal | balanced_accuracy: 0.3818 ± 0.2259; macro_f1: 0.3135 ± 0.2194; ordinal_mae: 0.7873 ± 0.4231 |
| `foodcravings` | ordinal | 659 | 42 | temporal_graph_ablation | balanced_accuracy: 0.1892 ± 0.1564; macro_f1: 0.09712 ± 0.09796; ordinal_mae: 1.377 ± 0.5384 |
| `foodcravings` | ordinal | 659 | 42 | feature_profile_graph | balanced_accuracy: 0.2591 ± 0.1931; macro_f1: 0.1771 ± 0.1276; ordinal_mae: 1.18 ± 0.634 |
| `foodcravings` | ordinal | 659 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2119 ± 0.2409; macro_f1: 0.1502 ± 0.2373; ordinal_mae: 1.801 ± 1.013 |
| `foodcravings` | ordinal | 659 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2119 ± 0.2409; macro_f1: 0.1502 ± 0.2373; ordinal_mae: 1.801 ± 1.013 |
| `indigestion` | ordinal | 658 | 42 | training_median_mode | balanced_accuracy: 0.2754 ± 0.2716; macro_f1: 0.162 ± 0.2679; ordinal_mae: 1.1 ± 0.6688 |
| `indigestion` | ordinal | 658 | 42 | within_participant_temporal | balanced_accuracy: 0.5287 ± 0.2794; macro_f1: 0.4349 ± 0.262; ordinal_mae: 0.5397 ± 0.4338 |
| `indigestion` | ordinal | 658 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2521 ± 0.2427; macro_f1: 0.1315 ± 0.1617; ordinal_mae: 1.137 ± 0.5941 |
| `indigestion` | ordinal | 658 | 42 | feature_profile_graph | balanced_accuracy: 0.4147 ± 0.2944; macro_f1: 0.3227 ± 0.2998; ordinal_mae: 0.86 ± 0.7204 |
| `indigestion` | ordinal | 658 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2702 ± 0.3133; macro_f1: 0.2164 ± 0.3223; ordinal_mae: 1.393 ± 1.028 |
| `indigestion` | ordinal | 658 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2702 ± 0.3133; macro_f1: 0.2164 ± 0.3223; ordinal_mae: 1.393 ± 1.028 |
| `bloating` | ordinal | 659 | 42 | training_median_mode | balanced_accuracy: 0.223 ± 0.2385; macro_f1: 0.1197 ± 0.226; ordinal_mae: 1.291 ± 0.6424 |
| `bloating` | ordinal | 659 | 42 | within_participant_temporal | balanced_accuracy: 0.4507 ± 0.23; macro_f1: 0.3592 ± 0.1996; ordinal_mae: 0.5981 ± 0.364 |
| `bloating` | ordinal | 659 | 42 | temporal_graph_ablation | balanced_accuracy: 0.2093 ± 0.199; macro_f1: 0.1201 ± 0.1423; ordinal_mae: 1.293 ± 0.5609 |
| `bloating` | ordinal | 659 | 42 | feature_profile_graph | balanced_accuracy: 0.3589 ± 0.2841; macro_f1: 0.2886 ± 0.2523; ordinal_mae: 1.027 ± 0.7203 |
| `bloating` | ordinal | 659 | 42 | heterogeneous_gnn | balanced_accuracy: 0.2222 ± 0.268; macro_f1: 0.1728 ± 0.2679; ordinal_mae: 1.563 ± 1.032 |
| `bloating` | ordinal | 659 | 42 | gnn_without_message_passing | balanced_accuracy: 0.2222 ± 0.268; macro_f1: 0.1728 ± 0.2679; ordinal_mae: 1.563 ± 1.032 |
| `flow_color` | categorical | 627 | 42 | training_median_mode | balanced_accuracy: 0.3885 ± 0.1848; macro_f1: 0.3436 ± 0.1967 |
| `flow_color` | categorical | 627 | 42 | within_participant_temporal | balanced_accuracy: 0.6771 ± 0.2321; macro_f1: 0.5649 ± 0.2444 |
| `flow_color` | categorical | 627 | 42 | temporal_graph_ablation | balanced_accuracy: 0.3885 ± 0.1848; macro_f1: 0.3436 ± 0.1967 |
| `flow_color` | categorical | 627 | 42 | feature_profile_graph | balanced_accuracy: 0.3556 ± 0.1847; macro_f1: 0.2965 ± 0.1701 |
| `flow_color` | categorical | 627 | 42 | heterogeneous_gnn | balanced_accuracy: 0.3885 ± 0.1848; macro_f1: 0.3436 ± 0.1967 |
| `flow_color` | categorical | 627 | 42 | gnn_without_message_passing | balanced_accuracy: 0.3885 ± 0.1848; macro_f1: 0.3436 ± 0.1967 |

Targets hidden for scoring by feature: `appetite` 658, `bloating` 659, `cramps` 658, `estrogen` 1044, `exerciselevel` 658, `fatigue` 659, `flow_color` 627, `flow_volume` 627, `foodcravings` 659, `headaches` 658, `indigestion` 658, `lh` 1044, `moodswing` 658, `pdg` 356, `sleepissue` 659, `sorebreasts` 659, `stress` 658
