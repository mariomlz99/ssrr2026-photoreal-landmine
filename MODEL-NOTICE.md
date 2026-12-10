# SSRR YOLO11 model and software notices

The SSRR reproduction software as a whole and the 71 fine-tuned YOLO11 checkpoints listed in `DATA.md` are distributed under the GNU Affero General Public License, version 3. A copy accompanies the release in [LICENSE](LICENSE).

## Model provenance and source

Ultralytics developed the YOLO11 implementation and supplied the COCO-pretrained YOLO11n, YOLO11s and YOLO11l starting weights. The SSRR authors fine-tuned those models on the study datasets. The 71 released checkpoints record save dates from 17 to 28 June 2026, Ultralytics version `8.4.53` and an AGPL-3.0 notice. The two supplementary controls are documented separately in the repository. See the [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/), [upstream source at v8.4.53](https://github.com/ultralytics/ultralytics/tree/v8.4.53) and [upstream license](https://github.com/ultralytics/ultralytics/blob/v8.4.53/LICENSE).

The [July 2026 source release](https://github.com/mariomlz99/ssrr2026-photoreal-landmine/tree/20a59b963b4f5766cbae102ca33bfb7c9d67a18c) documents the main-study checkpoints. It includes the training and evaluation programs, study configurations, dependency versions and shell scripts. The SSRR synthetic training script supplies its own Albumentations transform to the Ultralytics training process at runtime. The [camera-ready source revision](https://github.com/mariomlz99/ssrr2026-photoreal-landmine/tree/a92604b03a9856eb1c240742ac32ed89591e91f5) also documents the supplementary controls. Dataset acquisition is described in the data guide in each revision.

## Earlier code releases

Earlier releases carried a project MIT notice, copyright © 2026 Mario Malizia. Recipients retain the permissions granted on the original project code they received under MIT. The original notice is preserved in [LICENSES/MIT.txt](LICENSES/MIT.txt). Ultralytics software and model weights carry their upstream license.

The SSRR software license applies to the combined software release. Separately obtained dependencies, datasets, logos, the paper and third-party media retain their respective terms. The historical project MIT notice does not grant rights to Ultralytics material or other third-party works.
