"""inference_file.py for several poses in one process: the model is loaded once. --resident keeps the GPU modules
and activations on the GPU (Transformer_8.set_resident), same arithmetic as the original. Skips the poses whose
<folder_save>/<pose>.png exists, like the run_ps.sh loop."""
import argparse
import logging
import os
import time

from run import run
from utils import load_model

parser = argparse.ArgumentParser()
parser.add_argument("--path_objs", nargs="+", required=True, help="pose folders (images + mask.png)")
parser.add_argument("--folder_save", required=True)
parser.add_argument("--nb_img", type=int, default=-1)
parser.add_argument("--cuda", action="store_true")
parser.add_argument("--resident", action="store_true")
parser.add_argument("--gpu_norm", action="store_true", help="palier B (with --resident): norm, output_block on GPU")
parser.add_argument("--batch_encoder", type=int, help="palier B (with --resident): images per block batch")
parser.add_argument("--batch_transformer", type=int, help="palier B (with --resident): pixels per light/pool batch")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

start = time.time()
model = load_model(path_weight="weights", cuda=args.cuda, mode_inference=True, calibrated=False)
if args.resident:
    model.set_resident(gpu_norm=args.gpu_norm)
    model.set_batch_sizes(encoder=args.batch_encoder, transformer=args.batch_transformer)
else:
    assert not (args.gpu_norm or args.batch_encoder or args.batch_transformer), "palier B options need --resident"
logger.info(f"Model loaded successfully in {time.time() - start:.2f}s (resident: {args.resident}, gpu_norm: "
            f"{args.gpu_norm}, batch_encoder: {args.batch_encoder}, batch_transformer: {args.batch_transformer})")

for path_obj in args.path_objs:
    obj_name = os.path.basename(os.path.normpath(path_obj))
    if os.path.exists(os.path.join(args.folder_save, f"{obj_name}.png")):
        logger.info(f"skip {obj_name}: normal map exists")
        continue
    start = time.time()
    run(model=model, path_obj=path_obj, nb_img=args.nb_img, folder_save=args.folder_save, obj_name=obj_name,
        calibrated=False)
    logger.info(f"Inference of {obj_name} completed successfully in {time.time() - start:.2f}s")
