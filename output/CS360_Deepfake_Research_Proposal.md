Victor Serra, Anwit Ghoroi

Research Proposal CS360

Title: Challenges Detecting Deepfakes: Measuring the Effects of Compression and Resizing

Deepfake videos can be used for impersonation, scams, and misinformation. Detection tools offer one defense, but their usefulness depends on whether they remain reliable after ordinary edits. Recent research examines frequency biases [1], generalization across manipulated videos [2, 3], visual-language detection [4], and broader synthetic-video detection [5]. These studies motivate our project: measuring how compression and resizing affect existing detectors under controlled conditions.

We chose this topic because an attacker can edit an existing fake without knowing how a detector works. **Our main research question is: How much do compression and resizing increase the number of deepfakes that pretrained detectors classify as real?** We assume the attacker controls the media file but cannot access model internals. Creating deepfakes, cloning voices, live calls, and training improved detectors are outside our main scope.

We will request FaceForensics++ through its official access form and use the supplied download script after approval [6]. It provides original videos and labeled facial manipulations, allowing us to retain source-video relationships. We will target 100 real and 100 manipulated test videos, balanced across two manipulation methods where feasible, and extract ten evenly spaced frames per video. We will prefer the raw release; if storage requires c23 videos, we will document that existing compression. Celeb-DF v2 is our backup or optional second dataset and also requires an access request [7]. We will follow dataset terms and preserve labels and source identifiers.

We will build a Python pipeline using two available deepfake-trained checkpoints, initially considering Xception and EfficientNet-B4, with MesoInception as an alternative. We will verify checkpoint availability and training splits before selecting the final models, exclude known training overlap, and keep related videos together when separating validation from testing. Starting from each original extracted frame, we will independently apply JPEG quality levels of 95, 75, 50, and 25, and resizing to 75%, 50%, and 25% of its original dimensions. Both classes receive identical edits and consistent model-specific preprocessing. Combined edits are an optional extension. This tests image degradation on video frames, not a full simulation of a social-media video codec.

Our deliverables will be reproducible scripts, a sample manifest, a CSV of labels and detector scores, and comparison tables and graphs. We will average frame scores within each video and report video-level ROC-AUC, missed-fake rates, false-positive rates, and changes from baseline. Each detector will use a threshold chosen on separate validation data and fixed across test conditions. We will report processing failures separately and estimate uncertainty by resampling related source-video groups. Success means obtaining a repeatable comparison; little or no performance loss is also a valid finding.

We will first secure data access and run a small pilot, then collect baseline scores, apply edits, and analyze results together. We will not use repeatedly modified GIFs as independent samples: their prior processing and shared origins would complicate comparisons. If we later add a small generated set, we will use consented source clips, retain real controls, and report it separately. Our conclusions will be limited to the selected datasets, models, and edits; detection failures alone do not show that people would find the fakes convincing.

## References

1. Hossein Kashiani, Niloufar Alipour Talemi, and Fatemeh Afghah. FreqDebias: Towards Generalizable Deepfake Detection via Consistency-Driven Frequency Debiasing. CVPR, 2025. [Source](https://openaccess.thecvf.com/content/CVPR2025/html/Kashiani_FreqDebias_Towards_Generalizable_Deepfake_Detection_via_Consistency-Driven_Frequency_Debiasing_CVPR_2025_paper.html)

2. Zhiyuan Yan et al. Generalizing Deepfake Video Detection with Plug-and-Play: Video-Level Blending and Spatiotemporal Adapter Tuning. CVPR, 2025. [Source](https://openaccess.thecvf.com/content/CVPR2025/html/Yan_Generalizing_Deepfake_Video_Detection_with_Plug-and-Play_Video-Level_Blending_and_Spatiotemporal_CVPR_2025_paper.html)

3. Yue-Hua Han, Tai-Ming Huang, Kai-Lung Hua, and Jun-Cheng Chen. Towards More General Video-based Deepfake Detection through Facial Component Guided Adaptation for Foundation Model. CVPR, 2025. [Source](https://openaccess.thecvf.com/content/CVPR2025/html/Han_Towards_More_General_Video-based_Deepfake_Detection_through_Facial_Component_Guided_CVPR_2025_paper.html)

4. Ke Sun et al. Towards General Visual-Linguistic Face Forgery Detection. CVPR, 2025. [Source](https://openaccess.thecvf.com/content/CVPR2025/html/Sun_Towards_General_Visual-Linguistic_Face_Forgery_Detection_CVPR_2025_paper.html)

5. Rohit Kundu et al. Towards a Universal Synthetic Video Detector: From Face or Background Manipulations to Fully AI-Generated Content. CVPR, 2025. [Source](https://openaccess.thecvf.com/content/CVPR2025/html/Kundu_Towards_a_Universal_Synthetic_Video_Detector_From_Face_or_Background_CVPR_2025_paper.html)

6. Andreas Rössler et al. FaceForensics++: Learning to Detect Manipulated Facial Images. ICCV, 2019. Official dataset repository and access instructions. [Source](https://github.com/ondyari/FaceForensics)

7. Yuezun Li, Xin Yang, Pu Sun, Honggang Qi, and Siwei Lyu. Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics. CVPR, 2020. Official dataset repository and access instructions. [Source](https://github.com/yuezunli/celeb-deepfakeforensics)