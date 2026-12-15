# Source ledger

The file list and SHA-256 digests in training/source_files.json identify the 107 public files used for preparation. Their total download size is 263,641,074 bytes. The program does not execute downloaded code. No external service received the user's frames.

| Source | Training | Validation | Test | Annotation scope |
|---|---:|---:|---:|---|
| [Find This Base via keremberke](https://huggingface.co/datasets/keremberke/clash-of-clans-object-detection) | 86 | 24 | 13 | 16 source categories mapped to 13 COCFARM families, including merged hero pads. Two near-duplicate training views removed. |
| [PranjalSeluriyal](https://huggingface.co/datasets/PranjalSeluriyal/Pranjal-ClashOfClan-yolo11) | 63 | 3 | 2 | 21 original training scenes with three augmented views each. Labels include TH14–17, defenses, resources and utility buildings. Hero characters and seasonal items excluded. |
| [5wybysbth](https://huggingface.co/datasets/5wybysbth/ClashOfClans-HomeVillage-Detection) | 40 | 5 | 5 | Air Defense only. One in ten sorted images allocated to validation and one in ten to test. |
| Private COCFARM captures | 29 | 0 | 16 | 45 distinct scouting frames from the two supplied ZIPs. Only visually estimated Town Hall boxes used. Unverified v3 predictions excluded. |

Training contains 218 files across 176 source groups, 6,546 baseline boxes and 868 extra boxes. Source groups do not prove village independence. The two public exports with predefined splits retain their splits. Matching source IDs and high-similarity 1,024-bit dHash views are filtered before training. Overlap with historical v3 fitting cannot be ruled out.

The starting point was the [COCFARM v3 YOLO11s ONNX export](https://huggingface.co/azttech/cocfarm-tactical-onnx), SHA-256 a4d7e263133aff1ef68b42d373ba75fef420ec6906c6a973ce2b332774c918f3. The prior training metadata names additional sources. This run used only the rows above. It recovered fused network tensors, retrained the network, adapted the Town Hall scores and trained an optional auxiliary head. All inferences use local weights.

Find This Base's original dataset README and the 5wybysbth dataset card identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pranjal's Roboflow export says CC BY 4.0 while its Hugging Face card says AGPL-3.0. Both notices are included. Ultralytics identifies its code and the exported model metadata as AGPL-3.0. Keep attribution, review the different notices and confirm redistribution rights before a public release. No license for game artwork is granted here.

Other checks included Kaggle, Roboflow Universe and GitHub. The Paul Nguyen export describes the same Find This Base data. The public roshanasad model repository exposed weights only. Two Roboflow exports required authentication. Kaggle's semantic map listing had an unknown license. A restricted segmentation dataset explicitly excludes bot use. Those sources were not added. This is a usable public subset, not a claim that every possible source was obtained.

The 35 families comprise the original 22 plus Multi-Archer Tower, Ricochet Cannon, Multi-Gear Tower, Army Camp, Barracks, Blacksmith, Builder Hut, Helper Hut, Hero Hall, Laboratory, Pet House, Spell Factory and Workshop. The pilot's proposed Super Wizard, Firecracker Tower, Spiky Tower and Guardian Shrine classes lacked suitable annotations. Several types are grouped, such as collectors, hero pads and Town Hall levels. The model does not distinguish every variant.
