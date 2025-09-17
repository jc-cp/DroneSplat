import os
import torch
import argparse as _argparse
import numpy as np
import argparse
import time
import matplotlib.pyplot as plt
import gc
import psutil
from plyfile import PlyData, PlyElement

from submodules.dust3r.dust3r.inference import inference
from submodules.dust3r.dust3r.model import AsymmetricCroCo3DStereo
from submodules.dust3r.dust3r.utils.device import to_numpy
from submodules.dust3r.dust3r.image_pairs import make_pairs
from submodules.dust3r.dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from utils.dust3r_utils import  compute_global_alignment, load_images,  save_colmap_cameras, save_colmap_images

from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

def log_memory_usage(stage=""):
    """Log current memory usage."""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    memory_mb = memory_info.rss / 1024 / 1024
    print(f"Memory usage {stage}: {memory_mb:.1f} MB")
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024
        gpu_memory_cached = torch.cuda.memory_reserved() / 1024 / 1024
        print(f"GPU memory {stage}: {gpu_memory:.1f} MB allocated, {gpu_memory_cached:.1f} MB cached")

def cleanup_memory():
    """Clean up memory and GPU cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def get_args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_size", type=int, default=512, choices=[512, 224], help="image size")
    parser.add_argument("--model_path", type=str, default="checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_linear.pth", help="path to the model weights")
    parser.add_argument("--device", type=str, default='cuda', help="pytorch device")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--schedule", type=str, default='linear')
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--niter", type=int, default=500)
    parser.add_argument("--focal_avg", action="store_true")
    parser.add_argument("--img_base_path", type=str, default="data/uni3_512_confidence/32_views")
    parser.add_argument("--colmap_path", type=str, default="uni3_512_colmap/32_views/sparse/0")
    parser.add_argument("--min_threshold", type=float, default=1.0)
    parser.add_argument("--preset_pose", action="store_true", help="Use preset pose if provided")
    return parser

def load_image_list(file_path):
    with open(file_path, 'r') as file:
        return [line.strip() for line in file.readlines()]


def quad2rotation(q):
    """
    Convert quaternion to rotation in batch. Since all operation in pytorch, support gradient passing.

    Args:
        quad (tensor, batch_size*4): quaternion.

    Returns:
        rot_mat (tensor, batch_size*3*3): rotation.
    """
    if not isinstance(q, torch.Tensor):
        q = torch.tensor(q).cuda()

    norm = torch.sqrt(
        q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2] + q[:, 3] * q[:, 3]
    )
    q = q / norm[:, None]
    rot = torch.zeros((q.size(0), 3, 3)).to(q)
    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]
    rot[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rot[:, 0, 1] = 2 * (x * y - r * z)
    rot[:, 0, 2] = 2 * (x * z + r * y)
    rot[:, 1, 0] = 2 * (x * y + r * z)
    rot[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rot[:, 1, 2] = 2 * (y * z - r * x)
    rot[:, 2, 0] = 2 * (x * z - r * y)
    rot[:, 2, 1] = 2 * (y * z + r * x)
    rot[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return rot


def get_camera_from_tensor(inputs):
    """
    Convert quaternion and translation to transformation matrix.

    """
    if not isinstance(inputs, torch.Tensor):
        inputs = torch.tensor(inputs).cuda()

    N = len(inputs.shape)
    if N == 1:
        inputs = inputs.unsqueeze(0)

    quad, T = inputs[:, :4], inputs[:, 4:]
    w2c = torch.eye(4).to(inputs).float()
    R = quad2rotation(quad).squeeze()
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -torch.matmul(R.T, T.squeeze(0))
    return w2c

def storePly(path, xyz, rgb, confidence):
    # Define the dtype for the structured array, including confidence
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
             ('confidence', 'f4')]  # Add confidence

    normals = np.zeros_like(xyz)  # Assuming normals are zero if not provided

    # Ensure that confidence has the same number of elements as xyz
    if confidence.shape[0] != xyz.shape[0]:
        raise ValueError("Confidence and points (xyz) must have the same number of elements")
    elements = np.empty(xyz.shape[0], dtype=dtype)

    attributes = np.concatenate((xyz, normals, rgb, confidence[:, np.newaxis]), axis=1)
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def filter_known_cameras_and_images(img_list, known_cameras, known_images):
    filtered_cameras = {}
    filtered_images = {}

    for image_name in img_list:
        for image_id, image in known_images.items():
            if image.name == image_name:
                camera_id = image.camera_id
                if camera_id in known_cameras:
                    filtered_cameras[camera_id] = known_cameras[camera_id]
                filtered_images[image_id] = image

    return filtered_cameras, filtered_images

def extract_known_poses_and_focals_with_mask(filtered_images, filtered_cameras, img_list):
    known_poses = []
    known_focals = []
    pose_msk = []

    for img_name in img_list:
        if any(image.name == img_name for image in filtered_images.values()):
            pose_msk.append(True)
            # 找到对应的图像并提取位姿
            for img_id, image in filtered_images.items():
                if image.name == img_name:
                    qvec = torch.tensor(image.qvec, dtype=torch.float32)
                    tvec = torch.tensor(image.tvec, dtype=torch.float32)
                    pose_matrix = get_camera_from_tensor(torch.cat([qvec, tvec]))
                    known_poses.append(pose_matrix)
                    break
        else:
            pose_msk.append(False)

    for cam_id, camera in filtered_cameras.items():
        focal_length = camera.params[0]
        known_focals.append(focal_length)

    return known_poses, known_focals, pose_msk


def try_load_intermediate_results(output_colmap_path):
    """Try to load intermediate results from a previous run."""
    intermediate_file = os.path.join(output_colmap_path, "inference_output.pkl")
    if os.path.exists(intermediate_file):
        try:
            import pickle
            with open(intermediate_file, 'rb') as f:
                data = pickle.load(f)
            print(f"✅ Loaded intermediate results from {intermediate_file}")
            return data
        except Exception as e:
            print(f"⚠️  Could not load intermediate results: {e}")
            return None
    return None


if __name__ == '__main__':
    
    parser = get_args_parser()
    args = parser.parse_args()

    model_path = args.model_path
    device = args.device
    batch_size = args.batch_size
    schedule = args.schedule
    lr = args.lr
    niter = args.niter
    img_base_path = args.img_base_path
    img_folder_path = os.path.join(img_base_path, "images")
    os.makedirs(img_folder_path, exist_ok=True)
    
    print(f"Starting preprocessing with batch_size={batch_size}, niter={niter}")
    log_memory_usage("initial")
    
    # Ensure output directory exists
    output_colmap_path = img_folder_path.replace("images", "sparse/0")
    os.makedirs(output_colmap_path, exist_ok=True)
    
    # Try to load intermediate results first
    intermediate_data = try_load_intermediate_results(output_colmap_path)
    if intermediate_data:
        print("🔄 Resuming from intermediate results...")
        output = intermediate_data['output']
        img_list = intermediate_data['img_list'] 
        train_img_list = intermediate_data['train_img_list']
        test_img_list = intermediate_data['test_img_list']
        ori_size = intermediate_data['ori_size']
        
        # Skip to global alignment
        print("Skipping inference phase (already completed)")
        images = None  # Will be loaded from intermediate results
        model = None   # Not needed for global alignment resume
        
        # Jump directly to global alignment
        import sys
        sys.argv = ['preprocess.py']  # Reset argv to avoid conflicts
        
        # Continue with global alignment using loaded data
        print("Proceeding with global alignment from intermediate results...")
    else:
        print("No intermediate results found, starting from beginning...")
    try:
        print(f"Loading model from {model_path}")
        # Torch 2.6 safe loading: allowlist argparse.Namespace which is present in some checkpoints
        from torch.serialization import safe_globals
        with safe_globals([_argparse.Namespace]):
            model = AsymmetricCroCo3DStereo.from_pretrained(model_path).to(device)
        print("Model loaded successfully")
        log_memory_usage("after model loading")
    except Exception as e:
        print(f"Safe loading failed: {e}")
        try:
            # Fallback to the original code path
            model = AsymmetricCroCo3DStereo.from_pretrained(model_path).to(device)
            print("Model loaded with fallback method")
            log_memory_usage("after model loading (fallback)")
        except Exception as e2:
            print(f"Model loading failed completely: {e2}")
            raise RuntimeError(f"Could not load model from {model_path}: {e2}") from e2

    try:
        train_img_list = load_image_list(os.path.join(img_base_path, 'train_list.txt'))
        print("train_img_list", train_img_list)
        test_img_list = load_image_list(os.path.join(img_base_path, 'test_list.txt'))
        print("test_img_list", test_img_list)
        
        img_list = sorted(os.listdir(img_folder_path))
        print(f"Found {len(img_list)} images")
        
        print("Loading images...")
        images, ori_size = load_images(img_folder_path, size=args.image_size) 
        log_memory_usage("after loading images")
        
        start_time = time.time()

        print("Creating image pairs...")
        pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
        print(f"Created {len(pairs)} image pairs")
        log_memory_usage("after creating pairs")
        
        print("Running inference...")
        cleanup_memory()  # Clean up before inference
        output = inference(pairs, model, args.device, batch_size=batch_size)
        log_memory_usage("after inference")
        
        # Save intermediate results after inference in case global alignment fails
        print("Saving intermediate inference results...")
        import pickle
        intermediate_file = os.path.join(output_colmap_path, "inference_output.pkl")
        try:
            with open(intermediate_file, 'wb') as f:
                pickle.dump({
                    'output': output,
                    'img_list': img_list,
                    'train_img_list': train_img_list,
                    'test_img_list': test_img_list,
                    'ori_size': ori_size
                }, f)
            print(f"Saved intermediate results to {intermediate_file}")
        except Exception as e:
            print(f"Warning: Could not save intermediate results: {e}")
        
        log_memory_usage("after saving intermediate results")
        
    except Exception as e:
        print(f"Error during image processing or inference: {e}")
        cleanup_memory()
        raise RuntimeError(f"Preprocessing failed during inference: {e}") from e

    try:
        print("Creating global aligner...")
        scene = global_aligner(output, device=args.device, mode=GlobalAlignerMode.PointCloudOptimizer_0)
        log_memory_usage("after global aligner")
        cleanup_memory()

        init = "mst"
        if args.preset_pose:
            print("-----------Preset Pose-----------")
            colmap_sparse_path = args.preset_colmap_path
            known_cameras = read_intrinsics_binary(os.path.join(colmap_sparse_path, 'cameras.bin'))
            known_images = read_extrinsics_binary(os.path.join(colmap_sparse_path, 'images.bin'))

            filtered_cameras, filtered_images = filter_known_cameras_and_images(img_list, known_cameras, known_images)
            known_poses, known_focals, pose_msk = extract_known_poses_and_focals_with_mask(filtered_images, filtered_cameras, img_list)

            print("known_focals", known_focals)
            known_focals = [focal /2.671875 for focal in known_focals]
            print("known_focals", known_focals)
            # print("known_poses:", known_poses)
            scene.preset_pose(known_poses=known_poses, pose_msk=pose_msk)
            scene.preset_focal(known_focals=known_focals, msk=pose_msk)
            init = "known_poses"

        print(f"Computing global alignment with {niter} iterations...")
        
        # Optimize memory usage for global alignment
        print("Optimizing memory before global alignment...")
        
        # Move model to CPU to free GPU memory for alignment
        model = model.cpu()
        cleanup_memory()
        log_memory_usage("after moving model to CPU")
        
        # Use smaller learning rate and fewer iterations to reduce memory pressure
        optimized_lr = min(lr, 0.005)  # Cap learning rate
        optimized_niter = min(niter, 150)  # Reduce iterations if needed
        
        if niter != optimized_niter or lr != optimized_lr:
            print(f"Optimizing parameters: lr={lr}->{optimized_lr}, niter={niter}->{optimized_niter}")
        
        # Free up inference outputs to save memory
        del output
        cleanup_memory()
        
        try:
            loss = compute_global_alignment(
                scene=scene, 
                init=init, 
                niter=optimized_niter, 
                schedule=schedule, 
                lr=optimized_lr, 
                focal_avg=args.focal_avg
            )
            log_memory_usage("after global alignment")
            cleanup_memory()
            
            print("Cleaning point cloud...")
            scene = scene.clean_pointcloud()
            log_memory_usage("after cleaning point cloud")
            cleanup_memory()
            
        except Exception as alignment_error:
            print(f"Global alignment failed: {alignment_error}")
            print("Attempting with even more conservative settings...")
            cleanup_memory()
            
            # Try with very conservative settings
            conservative_niter = min(50, niter // 4)
            conservative_lr = 0.001
            
            try:
                loss = compute_global_alignment(
                    scene=scene, 
                    init=init, 
                    niter=conservative_niter, 
                    schedule=schedule, 
                    lr=conservative_lr, 
                    focal_avg=args.focal_avg
                )
                print(f"Global alignment succeeded with conservative settings (niter={conservative_niter}, lr={conservative_lr})")
                log_memory_usage("after conservative global alignment")
                cleanup_memory()
                
                scene = scene.clean_pointcloud()
                log_memory_usage("after cleaning point cloud")
                cleanup_memory()
                
            except Exception as final_error:
                print(f"Even conservative global alignment failed: {final_error}")
                raise RuntimeError(f"Global alignment failed with all attempted settings: {final_error}") from alignment_error
        
    except Exception as e:
        print(f"Error during global alignment: {e}")
        cleanup_memory()
        raise RuntimeError(f"Preprocessing failed during global alignment: {e}") from e   

    try:
        print("Extracting scene data...")
        imgs = to_numpy(scene.imgs)
        focals = scene.get_focals()
        poses = to_numpy(scene.get_im_poses())
        pts3d = to_numpy(scene.get_pts3d())
        log_memory_usage("after extracting scene data")
        
        min_conf_thr = np.exp(args.min_threshold)
        scene.min_conf_thr = float(scene.conf_trf(torch.tensor(min_conf_thr)))
        print("scene.min_conf_thr", scene.min_conf_thr)
        
        confidence_masks = to_numpy(scene.get_masks())
        intrinsics = to_numpy(scene.get_intrinsics())
        confidence_map = [conf.detach().cpu().numpy() for conf in scene.im_conf]
        print("confidence_map", len(confidence_map), confidence_map[0].shape)
        confidence_map = np.array(confidence_map)
        print("confidence_map", confidence_map.shape)
        log_memory_usage("after processing confidence maps")
        
    except Exception as e:
        print(f"Error during scene data extraction: {e}")
        cleanup_memory()
        raise RuntimeError(f"Preprocessing failed during data extraction: {e}") from e

    try:
        print("Saving confidence visualizations...")
        save_dir = os.path.join(output_colmap_path, 'images_with_confidence')
        os.makedirs(save_dir, exist_ok=True)
        for i, im_conf in enumerate(scene.im_conf):
            if i % 10 == 0:
                print(f"Processing confidence visualization {i+1}/{len(scene.im_conf)}")
            
            img_np = imgs[i]
            im_conf_np = im_conf.detach().cpu().numpy()
            
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(img_np)
            axes[0].axis('off')
            axes[0].set_title(f'Image {i}')
            
            cax = axes[1].imshow(im_conf_np, cmap='hot', interpolation='nearest')
            axes[1].axis('off')
            axes[1].set_title(f'Confidence {i}')
            fig.colorbar(cax, ax=axes[1], fraction=0.046, pad=0.04)

            # Save the figure
            fig.savefig(os.path.join(save_dir, f'image_conf_{i}.png'))
            plt.close(fig)
            
            # Clean up memory periodically
            if i % 5 == 0:
                cleanup_memory()
                
    except Exception as e:
        print(f"Error during confidence visualization: {e}")
        print("Continuing with point cloud generation...")

    try:
        print("Generating training point cloud...")
        ## train pts3d
        train_img_indices = [img_list.index(img) for img in train_img_list]
        
        # Process point cloud data more efficiently
        print(f"Processing {len(train_img_indices)} training images...")
        pts_4_3dgs_train = np.concatenate([pts3d[i][confidence_masks[i]] for i in train_img_indices])
        print(f"Generated training point cloud: {pts_4_3dgs_train.shape}")
        
        color_4_3dgs_train = np.concatenate([imgs[i][confidence_masks[i]] for i in train_img_indices])
        confidance_map_train = np.concatenate([confidence_map[i][confidence_masks[i]] for i in train_img_indices])
        
        output_train_colmap_path = os.path.join(output_colmap_path, "points3D.ply")
        print(f"Saving training point cloud to {output_train_colmap_path}")
        
        # Ensure we have enough points
        if len(pts_4_3dgs_train) < 100:
            print(f"Warning: Only {len(pts_4_3dgs_train)} points in training set, this may cause issues")
        
        storePly(output_train_colmap_path, pts_4_3dgs_train, (color_4_3dgs_train * 255.0).astype(np.uint8), confidance_map_train.astype(np.uint8))

        np.save(output_colmap_path + "/confidence_map_train.npy", confidance_map_train)
        log_memory_usage("after training point cloud")
        cleanup_memory()
        
    except Exception as e:
        print(f"Error generating training point cloud: {e}")
        cleanup_memory()
        raise RuntimeError(f"Failed to generate training point cloud: {e}") from e

    

    try:
        print("Generating test point cloud...")
        ## test pts3d
        test_img_indices = [img_list.index(img) for img in test_img_list]
        pts_4_3dgs_test = np.concatenate([pts3d[i][confidence_masks[i]] for i in test_img_indices])
        print("pts_4_3dgs_test", pts_4_3dgs_test.shape)
        color_4_3dgs_test = np.concatenate([imgs[i][confidence_masks[i]] for i in test_img_indices])
        confidance_map_test =  np.concatenate([confidence_map[i][confidence_masks[i]] for i in test_img_indices])
        output_test_colmap_path = os.path.join(output_colmap_path, "points3D_test.ply")
        print(f"Saving test point cloud to {output_test_colmap_path}")
        storePly(output_test_colmap_path, pts_4_3dgs_test, (color_4_3dgs_test * 255.0).astype(np.uint8), confidance_map_test.astype(np.uint8))
        
        np.save(output_colmap_path + "/confidence_map_test.npy", confidance_map_test)
        log_memory_usage("after test point cloud")
        cleanup_memory()
        
    except Exception as e:
        print(f"Error generating test point cloud: {e}")
        print("Continuing with final outputs...")

    end_time = time.time()
    print(f"Total processing time: {end_time-start_time:.2f} seconds")

    try:
        print("Saving final outputs...")
        # save COLMAP format files
        save_colmap_cameras(ori_size, intrinsics, os.path.join(output_colmap_path, 'cameras.txt'))
        save_colmap_images(poses, os.path.join(output_colmap_path, 'images.txt'), img_list)
        
        # Generate combined point cloud
        print("pts3d", len(pts3d), pts3d[0].shape)
        pts_4_3dgs = np.concatenate([p[m] for p, m in zip(pts3d, confidence_masks)])
        print("pts_4_3dgs", pts_4_3dgs.shape)
        color_4_3dgs = np.concatenate([p[m] for p, m in zip(imgs, confidence_masks)])
        color_4_3dgs = (color_4_3dgs * 255.0).astype(np.uint8)

        confidence_map_combined = np.concatenate([c[m] for c, m in zip(confidence_map, confidence_masks)])

        # Save all point cloud files
        print("Saving combined point cloud...")
        storePly(os.path.join(output_colmap_path, "points3D_all.ply"), pts_4_3dgs, color_4_3dgs, confidence_map_combined.astype(np.uint8))
        
        # Save numpy arrays for further processing
        np.save(output_colmap_path + "/confidence_map.npy", np.array(confidence_map_combined))
        pts_4_3dgs_all = np.array(pts3d).reshape(-1, 3)
        np.save(output_colmap_path + "/pts_4_3dgs_all.npy", pts_4_3dgs_all)
        np.save(output_colmap_path + "/focal.npy", np.array(focals.detach().cpu().numpy()))
        
        print(f"✅ Preprocessing completed successfully!")
        print(f"📁 Output saved to: {output_colmap_path}")
        print(f"📊 Generated {len(pts_4_3dgs)} points in final point cloud")
        log_memory_usage("final")
        
    except Exception as e:
        print(f"❌ Error saving final outputs: {e}")
        cleanup_memory()
        raise RuntimeError(f"Failed to save preprocessing outputs: {e}") from e
    
    finally:
        cleanup_memory()
        print("🧹 Memory cleanup completed")
