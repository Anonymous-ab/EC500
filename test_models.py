#!/usr/bin/env python3
"""Inference-only evaluation on the 30-scan sample manifest. No training is performed."""
import argparse, csv, json, math, random
from pathlib import Path
import numpy as np
import torch
import re
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, accuracy_score,
    f1_score, precision_score, recall_score, confusion_matrix)
from model_dinov3 import CovidDinoSliceAttention
from model_resnet50_gru import CovidResNetGRU
from model_medicalnet_3d import CovidMedicalNet3D

CLASS_NAMES=('covid','non-covid')
IMAGE_EXTENSIONS={'.jpg','.jpeg'}

def is_supported_image(path):
    name = path.name
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and (not name.startswith('._')) and (not name.startswith('.'))

def natural_key(path):
    import re
    return [int(part) if part.isdigit() else part.lower() for part in re.split('(\\d+)', path.name)]

def load_slice(path, image_size):
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f'Expected JPG/JPEG slice, got: {path}')
    with Image.open(path) as im:
        gray = im.convert('L')
        gray = gray.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = np.repeat(arr[None, :, :], 3, axis=0)
    return torch.from_numpy(arr.copy()).float()

class CTScanDataset(Dataset):

    def __init__(self, split_dir, csv_specs, class_names=('covid', 'non-covid'), image_size=224, max_slices=700, augment=False):
        self.split_dir = Path(split_dir)
        self.class_names = list(class_names)
        self.image_size = image_size
        self.max_slices = max_slices
        self.augment = augment
        self.samples = []
        self.records = []
        import pandas as pd
        for class_name, csv_path in csv_specs:
            csv_path = Path(csv_path)
            if not csv_path.is_file():
                raise FileNotFoundError(f'CSV not found: {csv_path}')
            frame = pd.read_csv(csv_path)
            required = {'ct_scan_name', 'data_centre'}
            if not required.issubset(frame.columns):
                raise ValueError(f'{csv_path} must contain columns {sorted(required)}; got {list(frame.columns)}')
            label = self.class_names.index(class_name)
            class_dir = self.split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f'Expected scan directory: {class_dir}')
            for row in frame.itertuples(index=False):
                scan_name = str(getattr(row, 'ct_scan_name'))
                centre = str(getattr(row, 'data_centre'))
                scan_dir = class_dir / scan_name
                if not scan_dir.is_dir():
                    print(f'WARNING: skipping CSV record {scan_name!r}: directory not found at {scan_dir}')
                    continue
                image_dir = scan_dir
                paths = [x for x in image_dir.iterdir() if is_supported_image(x)]
                paths = sorted(paths, key=natural_key)
                if not paths:
                    child_dirs = sorted([x for x in scan_dir.iterdir() if x.is_dir()], key=natural_key)
                    selected_dir = None
                    selected_paths = []
                    for child_dir in child_dirs:
                        candidate_paths = sorted([x for x in child_dir.rglob('*') if is_supported_image(x)], key=lambda x: natural_key(x.relative_to(child_dir)))
                        if candidate_paths:
                            selected_dir = child_dir
                            selected_paths = candidate_paths
                            break
                    if selected_dir is not None:
                        image_dir = selected_dir
                        paths = selected_paths
                        print(f'INFO: {scan_name}: no images directly in scan folder; using first image-containing subfolder {image_dir} ({len(paths)} slices)')
                if not paths:
                    raise RuntimeError(f'No supported image slices found directly in {scan_dir} or in its immediate subfolders')
                if len(paths) > max_slices:
                    ids = np.linspace(0, len(paths) - 1, num=max_slices).round().astype(int)
                    paths = [paths[i] for i in ids]
                scan_id = f'{class_name}/{scan_name}'
                self.samples.append((image_dir, paths, label, centre, scan_id))
                self.records.append({'scan_name': scan_id, 'label': label, 'data_centre': centre, 'class_name': class_name, 'folder_name': scan_name})
        if not self.samples:
            raise RuntimeError(f'No scans were indexed from CSV files in {self.split_dir}. Check that ct_scan_name values match existing scan directories.')
        ids = [r['scan_name'] for r in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate scan IDs found even after class qualification. Check for repeated ct_scan_name rows within the same class CSV.')
        print(f'{self.split_dir.name}: indexed {len(self.samples)} scans from CSV')
        for i, name in enumerate(self.class_names):
            print(f'  {name}: {sum((x[2] == i for x in self.samples))}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        scan_dir, slice_paths, label, centre, scan_name = self.samples[index]
        scan = torch.stack([load_slice(path, self.image_size) for path in slice_paths], dim=0)
        if self.augment:
            scan = augment_scan(scan)
        mean = scan.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = scan.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        scan = (scan - mean) / std
        return (scan, label, scan_name, centre)

def collate_scans(batch):
    scans, labels, scan_ids, centres = zip(*batch)
    lengths = torch.tensor([x.size(0) for x in scans], dtype=torch.long)
    batch_size = len(scans)
    max_len = int(lengths.max().item())
    _, channels, height, width = scans[0].shape
    padded = torch.zeros(batch_size, max_len, channels, height, width, dtype=scans[0].dtype)
    for i, scan in enumerate(scans):
        padded[i, :scan.size(0)] = scan
    return (padded, lengths, torch.tensor(labels, dtype=torch.long), list(scan_ids), [str(c) for c in centres])

def natural_key(path):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\d+)", str(path))]

def is_image(p):
    return p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith((".", "._"))

def read_slice(path, inplane_size):

    target = (int(inplane_size), int(inplane_size))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    with Image.open(path) as im:
        im = im.convert("L")
        im = ImageOps.contain(im, target, method=resampling)
        canvas = Image.new("L", target, color=0)
        left = (target[0] - im.width) // 2
        top = (target[1] - im.height) // 2
        canvas.paste(im, (left, top))
        return np.asarray(canvas, dtype=np.float32) / 255.0

class CTVolumeDataset(Dataset):
    def __init__(self, split_dir, csv_specs, volume_size=64, max_slices=700, augment=False):
        self.split_dir = Path(split_dir); self.volume_size = int(volume_size)
        self.max_slices = int(max_slices); self.augment = augment
        self.samples, self.records = [], []
        import pandas as pd
        for class_name, csv_path in csv_specs:
            frame = pd.read_csv(csv_path)
            required = {"ct_scan_name", "data_centre"}
            if not required.issubset(frame.columns):
                raise ValueError(f"{csv_path} must contain {sorted(required)}")
            label = CLASS_NAMES.index(class_name)
            class_dir = self.split_dir / class_name
            for row in frame.itertuples(index=False):
                scan_name, centre = str(row.ct_scan_name), str(row.data_centre)
                scan_dir = class_dir / scan_name
                if not scan_dir.is_dir():
                    print(f"WARNING: missing scan directory, skipping: {scan_dir}")
                    continue
                paths = sorted([p for p in scan_dir.iterdir() if is_image(p)], key=natural_key)
                if not paths:
                    for child in sorted([p for p in scan_dir.iterdir() if p.is_dir()], key=natural_key):
                        found = sorted([p for p in child.rglob("*") if is_image(p)],
                                       key=lambda p: natural_key(p.relative_to(child)))
                        if found:
                            paths = found
                            print(f"INFO: {scan_name}: using slice-containing subfolder {child}")
                            break
                if not paths: raise RuntimeError(f"No JPG slices found for {scan_dir}")
                if len(paths) > self.max_slices:
                    ids = np.linspace(0, len(paths)-1, self.max_slices).round().astype(int)
                    paths = [paths[i] for i in ids]
                scan_id = f"{class_name}/{scan_name}"
                self.samples.append((paths, label, centre, scan_id))
                self.records.append({"scan_name": scan_id, "label": label,
                                     "data_centre": centre, "class_name": class_name})
        if not self.samples: raise RuntimeError(f"No scans indexed in {self.split_dir}")
        ids = [x["scan_name"] for x in self.records]
        if len(ids) != len(set(ids)): raise ValueError("Duplicate class-qualified scan IDs in CSVs")
        print(f"{self.split_dir.name}: {len(self.samples)} scans indexed")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        paths, label, centre, scan_id = self.samples[idx]
        # Resize each 2D slice first 
        slices = np.stack(
            [read_slice(p, self.volume_size) for p in paths], axis=0
        )  # [D, volume_size, volume_size]
        volume = torch.from_numpy(slices.copy()).float()[None, None]  # [1,1,D,H,W]
        # Resample only the depth axis to obtain a fixed cubic 3D input volume.
        volume = F.interpolate(
            volume,
            size=(self.volume_size, self.volume_size, self.volume_size),
            mode="trilinear",
            align_corners=False
        )[0]  # [1,D,H,W]
        if self.augment: volume = augment_volume(volume)
        return volume, label, scan_id, centre

def collate_volumes(batch):
    vols, labels, ids, centres = zip(*batch)
    return (torch.stack(vols), torch.tensor(labels, dtype=torch.long),
            list(ids), [str(c) for c in centres])

def calculate_metrics(y_true,y_pred,covid_probs):
    y_true=np.asarray(y_true,dtype=int); y_pred=np.asarray(y_pred,dtype=int)
    covid_true=(y_true==0).astype(int); covid_pred=(y_pred==0).astype(int)
    tn=int(np.sum((covid_true==0)&(covid_pred==0))); fp=int(np.sum((covid_true==0)&(covid_pred==1)))
    fn=int(np.sum((covid_true==1)&(covid_pred==0))); tp=int(np.sum((covid_true==1)&(covid_pred==1)))
    auc=float(roc_auc_score(covid_true,covid_probs)) if len(np.unique(covid_true))==2 else None
    return {'accuracy':float(accuracy_score(y_true,y_pred)),
      'balanced_accuracy':float(balanced_accuracy_score(y_true,y_pred)),
      'macro_precision':float(precision_score(y_true,y_pred,average='macro',zero_division=0)),
      'macro_recall':float(recall_score(y_true,y_pred,average='macro',zero_division=0)),
      'macro_f1':float(f1_score(y_true,y_pred,average='macro',zero_division=0)),
      'covid_sensitivity':float(tp/(tp+fn)) if tp+fn else None,
      'specificity':float(tn/(tn+fp)) if tn+fp else None,'auc':auc,
      'confusion_matrix':confusion_matrix(y_true,y_pred,labels=[0,1]).tolist()}

def attach_reporting(m,expected_centres):
    pooled={k:m.get(k) for k in ('accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','covid_sensitivity','specificity','auc','loss','n_scans','confusion_matrix')}
    yt=np.asarray(m['labels']); yp=np.asarray(m['predictions'])
    pooled['class_metrics']={}
    for cls,name in ((0,'covid'),(1,'non_covid')):
        pooled['class_metrics'][name]={'precision':float(precision_score(yt,yp,labels=[cls],average='macro',zero_division=0)),
          'recall':float(recall_score(yt,yp,labels=[cls],average='macro',zero_division=0)),
          'f1':float(f1_score(yt,yp,labels=[cls],average='macro',zero_division=0)),'support':int(np.sum(yt==cls))}
    keys=('accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','covid_sensitivity','specificity','auc','loss')
    by=m.get('by_center',{}); macro={}
    for k in keys:
        vals=[by.get(str(c),{}).get(k) for c in expected_centres]
        vals=[float(v) for v in vals if v is not None and np.isfinite(v)]
        macro[k]=float(np.mean(vals)) if vals else None
    macro.update({'n_centers_expected':len(expected_centres),'n_centers_available':sum(str(c) in by for c in expected_centres),'centers':[str(c) for c in expected_centres]})
    m['pooled_scan_level']=pooled; m['four_center_macro']=macro
    m['center_macro_average']={k:(float(np.mean([v.get(k,np.nan) for v in by.values() if v.get(k) is not None and np.isfinite(v.get(k,np.nan))])) if any(v.get(k) is not None and np.isfinite(v.get(k,np.nan)) for v in by.values()) else float('nan')) for k in ('accuracy','auc','loss','macro_f1','macro_precision','macro_recall')}
    m['center_macro_average']['n_centers']=len(by)
    return m

def plot_test_center_metrics(metrics, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    centres=sorted(metrics['by_center'].keys())
    labels=['Overall','Center macro']+[f'Center {c}' for c in centres]
    for metric in ('auc','loss','macro_f1','accuracy'):
        vals=[metrics.get(metric,np.nan),metrics.get('four_center_macro',{}).get(metric,np.nan)]+[metrics['by_center'][c].get(metric,np.nan) for c in centres]
        vals=[np.nan if v is None else v for v in vals]
        fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar(labels,vals)
        ax.set_ylabel(metric.replace('_',' ').upper())
        ax.set_title(f'Held-out test {metric.replace("_"," ").title()} by center')
        if metric!='loss': ax.set_ylim(0,1.05)
        ax.grid(axis='y',alpha=0.25); fig.tight_layout()
        fig.savefig(Path(output_dir)/f'heldout_test_{metric}_by_center.png',dpi=200); plt.close(fig)

def save_json(obj,path):
    def conv(x):
        if isinstance(x,dict): return {str(k):conv(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [conv(v) for v in x]
        if isinstance(x,np.ndarray): return conv(x.tolist())
        if isinstance(x,(np.integer,)): return int(x)
        if isinstance(x,(np.floating,float)): return float(x) if np.isfinite(x) else None
        return x
    with open(path,'w') as f: json.dump(conv(obj),f,indent=2,allow_nan=False)

def build_model(model_name, config, checkpoint, args):
    if model_name == 'dinov3':
        # Initialize the backbone from the locally downloaded DINOv3 pretrained
        # model directory (config + pretrained weights). The fold-specific
        # fine-tuned checkpoint is loaded strictly immediately after this function
        # returns, and therefore supplies the final inference parameters.
        from transformers import AutoConfig, AutoModel

        pretrained_dir = Path(args.dino_pretrained_dir).expanduser().resolve()
        if not pretrained_dir.is_dir():
            raise FileNotFoundError(
                f'DINOv3 pretrained model directory not found: {pretrained_dir}'
            )
        if not (pretrained_dir / 'config.json').is_file():
            raise FileNotFoundError(
                f'Expected config.json inside DINOv3 directory: {pretrained_dir}'
            )

        backbone_config = AutoConfig.from_pretrained(
            str(pretrained_dir), local_files_only=True
        )
        if (backbone_config.model_type, backbone_config.hidden_size,
                backbone_config.patch_size) != ('dinov3_vit', 768, 16):
            raise ValueError(
                'The local DINOv3 model must be a DINOv3 ViT-B/16 '
                '(hidden_size=768, patch_size=16) checkpoint.'
            )

        # This loads the downloaded pretrained backbone weights locally.
        backbone = AutoModel.from_pretrained(
            str(pretrained_dir), config=backbone_config, local_files_only=True
        )
        return CovidDinoSliceAttention(
            backbone,
            slice_chunk_size=int(config.get('slice_chunk_size', 8)),
            use_checkpoint=False
        )
    if model_name == 'resnet50_gru':
        return CovidResNetGRU(num_classes=2, gru_hidden_size=128, dropout_p=0.2,
            cnn_chunk_size=int(config.get('cnn_chunk_size', 8)), use_checkpoint=False, resnet_weights='NONE')
    return CovidMedicalNet3D(None,
        resnet_depth=int(config.get('resnet_depth', 50)),
        fine_tune=config.get('fine_tune', checkpoint.get('fine_tune', 'layer4_fc')),
        classifier_type=config.get('classifier_type', checkpoint.get('classifier_type', 'mlp')),
        dropout=float(config.get('mlp_dropout', checkpoint.get('mlp_dropout', 0.3))),
        mlp_hidden_dims=tuple(config.get('mlp_hidden_dims', checkpoint.get('mlp_hidden_dims', [256]))))


def infer_one_checkpoint(model_name, checkpoint_path, expected_fold, loader, args, device):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'model_state_dict' not in ckpt:
        raise KeyError(f'{checkpoint_path} does not contain model_state_dict')
    if 'fold' in ckpt and int(ckpt['fold']) != expected_fold:
        raise ValueError(f'{checkpoint_path}: expected zero-based fold {expected_fold}, found {ckpt["fold"]}')
    config = ckpt.get('config', {})
    model = build_model(model_name, config, ckpt, args)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.to(device).eval()
    del ckpt
    probs, labels, scan_ids, centres = [], [], [], []
    use_amp = bool(args.amp and device.type == 'cuda')
    with torch.no_grad():
        for batch in tqdm(loader, desc=f'Fold {expected_fold + 1}/5'):
            if model_name in ('dinov3', 'resnet50_gru'):
                x, lengths, y, sids, cs = batch
                x = x.to(device); y = y.to(device)
                with torch.cuda.amp.autocast(enabled=use_amp): logits = model(x, lengths)
            else:
                x, y, sids, cs = batch
                x = x.to(device); y = y.to(device)
                with torch.cuda.amp.autocast(enabled=use_amp): logits = model(x)
            p = torch.softmax(logits.float(), dim=1)
            probs.extend(p[:, 0].cpu().tolist())
            labels.extend(y.cpu().tolist()); scan_ids.extend(sids); centres.extend(cs)
    del model
    if device.type == 'cuda': torch.cuda.empty_cache()
    return np.asarray(probs, dtype=float), labels, scan_ids, centres


def main():
    ap = argparse.ArgumentParser(description='Five-checkpoint ensemble inference on 30 stratified independent validation scans')
    ap.add_argument('--model', required=True, choices=['dinov3', 'resnet50_gru', 'medicalnet3d'])
    ap.add_argument('--data-root', required=True, help='Root containing val/covid and val/non-covid scan folders')
    ap.add_argument('--val-covid-csv', required=True, help='Independent validation CSV; must contain ct_scan_name,data_centre')
    ap.add_argument('--val-non-covid-csv', required=True, help='Independent validation CSV; must contain ct_scan_name,data_centre')
    ap.add_argument('--sample-json', default='test_samples_30.json', help='Manifest created by create_test_samples.py')
    ap.add_argument('--checkpoints', nargs=5, required=True, metavar=('FOLD1','FOLD2','FOLD3','FOLD4','FOLD5'),
                    help='Exactly five best_model.pt files in fold order 1,2,3,4,5')
    ap.add_argument('--output-dir', default='test_outputs'); ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--num-workers', type=int, default=2); ap.add_argument('--amp', action='store_true')
    ap.add_argument('--image-size', type=int, default=224); ap.add_argument('--volume-size', type=int, default=128)
    ap.add_argument('--max-slices', type=int, default=700)
    ap.add_argument('--dino-pretrained-dir', default=None,
                    help='Local Hugging Face DINOv3 ViT-B/16 directory containing config.json and pretrained model weights (model.safetensors or pytorch_model.bin). Required for --model dinov3.')
    args = ap.parse_args()
    if args.model == 'dinov3' and not args.dino_pretrained_dir:
        ap.error('--dino-pretrained-dir is required when --model dinov3')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    if args.model == 'dinov3':
        print('DINOv3 local pretrained directory:', Path(args.dino_pretrained_dir).expanduser().resolve())
    sample = json.loads(Path(args.sample_json).read_text())
    if sample.get('source_split') != 'val':
        raise ValueError('The 30-scan manifest must be generated from the independent val split, not a CV training fold.')
    selected = {x['scan_id'] for x in sample['samples']}
    if len(selected) != 30 or len(sample['samples']) != 30:
        raise ValueError('Expected exactly 30 unique scan IDs in sample JSON')
    if sum(x['label'] == 0 for x in sample['samples']) != 15 or sum(x['label'] == 1 for x in sample['samples']) != 15:
        raise ValueError('Manifest must contain exactly 15 COVID and 15 non-COVID scans')
    expected_counts = sample.get('center_class_counts', {})
    if not expected_counts:
        raise ValueError('Manifest is missing center_class_counts.')
    manifest_centers = {str(c) for c in expected_counts}
    sample_centers = {str(x['data_centre']) for x in sample['samples']}
    if manifest_centers != sample_centers:
        raise ValueError(
            f'Manifest center summary does not match sample records: '
            f'{manifest_centers} vs {sample_centers}'
        )
    # A center is allowed to contain only one class. Verify the JSON summary
    # against the actual selected records instead of requiring both classes
    # to be present at every center.
    observed_counts = {}
    for center in manifest_centers:
        observed_counts[center] = {
            'covid': sum(
                str(x['data_centre']) == center and x['class_name'] == 'covid'
                for x in sample['samples']
            ),
            'non-covid': sum(
                str(x['data_centre']) == center and x['class_name'] == 'non-covid'
                for x in sample['samples']
            ),
        }
        declared = expected_counts.get(center, expected_counts.get(str(center), {}))
        for class_name in ('covid', 'non-covid'):
            if int(declared.get(class_name, 0)) != observed_counts[center][class_name]:
                raise ValueError(
                    f'Center count mismatch for center {center}, {class_name}: '
                    f'manifest summary={declared.get(class_name, 0)}, '
                    f'actual records={observed_counts[center][class_name]}'
                )

    root = Path(args.data_root); val_dir = root / 'val'
    specs = [('covid', args.val_covid_csv), ('non-covid', args.val_non_covid_csv)]
    filtered = []; tmp = Path(args.output_dir); tmp.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    expected = {x['scan_id']: (int(x['label']), str(x['data_centre'])) for x in sample['samples']}
    found = {}
    # Deliberately traverse EVERY row in both complete validation CSVs. Only rows
    # whose class-qualified scan ID appears in the JSON manifest are retained.
    for cls, csv_path in specs:
        df = pd.read_csv(csv_path)
        required = {'ct_scan_name', 'data_centre'}
        if not required.issubset(df.columns):
            raise ValueError(f'{csv_path} must contain {required}')
        matched_rows = []
        label = CLASS_NAMES.index(cls)
        for row in df.itertuples(index=False):
            scan_name = str(getattr(row, 'ct_scan_name'))
            centre = str(getattr(row, 'data_centre'))
            scan_id = f'{cls}/{scan_name}'
            if scan_id not in selected:
                continue
            if scan_id in found:
                raise ValueError(f'Duplicate scan ID encountered in validation CSVs: {scan_id}')
            if expected[scan_id] != (label, centre):
                raise ValueError(f'Manifest label/center mismatch for {scan_id}: CSV={(label, centre)}, JSON={expected[scan_id]}')
            found[scan_id] = (label, centre)
            matched_rows.append({'ct_scan_name': scan_name, 'data_centre': centre})
        if matched_rows:
            out_csv = tmp / f'_filtered_val_{cls}.csv'
            pd.DataFrame(matched_rows, columns=['ct_scan_name', 'data_centre']).to_csv(out_csv, index=False)
        else:
            # Keep a header-only CSV so the dataset constructor can handle it consistently.
            out_csv = tmp / f'_filtered_val_{cls}.csv'
            pd.DataFrame(columns=['ct_scan_name', 'data_centre']).to_csv(out_csv, index=False)
        filtered.append((cls, str(out_csv)))
    missing_from_csv = selected - set(found)
    if missing_from_csv:
        raise RuntimeError(f'The following JSON samples were not found while traversing the complete validation CSVs: {sorted(missing_from_csv)}')
    if len(found) != 30:
        raise RuntimeError(f'Expected to find exactly 30 manifest samples in the complete validation CSVs; found {len(found)}')
    if args.model in ('dinov3', 'resnet50_gru'):
        ds = CTScanDataset(val_dir, filtered, class_names=CLASS_NAMES, image_size=args.image_size, max_slices=args.max_slices, augment=False)
        ds.samples = [x for x in ds.samples if x[4] in selected]; ds.records = [x for x in ds.records if x['scan_name'] in selected]
        collate = collate_scans
    else:
        ds = CTVolumeDataset(val_dir, filtered, volume_size=args.volume_size, max_slices=args.max_slices, augment=False)
        ds.samples = [x for x in ds.samples if x[3] in selected]; ds.records = [x for x in ds.records if x['scan_name'] in selected]
        collate = collate_volumes
    actual = {x['scan_name'] for x in ds.records}
    if actual != selected: raise RuntimeError(f'Missing samples from validation CSV/folders: {sorted(selected-actual)}; unexpected: {sorted(actual-selected)}')
    for rec in ds.records:
        if (int(rec['label']), str(rec['data_centre'])) != expected[rec['scan_name']]:
            raise ValueError(f'Manifest label/center mismatch: {rec}')
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=collate, pin_memory=device.type == 'cuda')

    fold_probabilities = []
    reference_labels = reference_ids = reference_centres = None
    for fold_idx, checkpoint_path in enumerate(args.checkpoints):
        cp = Path(checkpoint_path)
        if not cp.is_file(): raise FileNotFoundError(f'Fold {fold_idx+1} checkpoint not found: {cp}')
        print(f'Loading fold {fold_idx+1} checkpoint: {cp}')
        p, labels, ids, centres = infer_one_checkpoint(args.model, cp, fold_idx, loader, args, device)
        if reference_ids is None:
            reference_labels, reference_ids, reference_centres = labels, ids, centres
        elif ids != reference_ids or labels != reference_labels or centres != reference_centres:
            raise RuntimeError(f'Fold {fold_idx+1} predictions are not aligned to the same scan order')
        fold_probabilities.append(p)
    # Original training scripts use the arithmetic mean of five fold COVID probabilities.
    mean_covid_probs = np.mean(np.stack(fold_probabilities, axis=0), axis=0)
    ys = np.asarray(reference_labels, dtype=int)
    ps = (mean_covid_probs < 0.5).astype(int)  # class 0 is COVID; class 1 is non-COVID
    correct_probs = np.where(ys == 0, mean_covid_probs, 1.0 - mean_covid_probs)
    losses = -np.log(np.clip(correct_probs, 1e-12, 1.0))
    m = calculate_metrics(ys, ps, mean_covid_probs.tolist())
    m.update({'loss': float(np.mean(losses)), 'n_scans': len(ys), 'labels': ys.tolist(),
              'predictions': ps.tolist(), 'covid_probabilities': mean_covid_probs.tolist(),
              'scan_ids': reference_ids, 'centres': reference_centres,
              'n_models_ensembled': 5, 'ensemble_method': 'arithmetic mean of five fold COVID probabilities'})
    m['by_center'] = {}
    for c in sorted(set(reference_centres)):
        ix = [i for i, v in enumerate(reference_centres) if str(v) == str(c)]
        cm = calculate_metrics(ys[ix], ps[ix], mean_covid_probs[ix].tolist())
        cm.update({'loss': float(np.mean(losses[ix])), 'n_scans': len(ix),
                   'n_covid': int(np.sum(ys[ix] == 0)), 'n_non_covid': int(np.sum(ys[ix] == 1))})
        m['by_center'][str(c)] = cm
    attach_reporting(m, sorted(expected_counts.keys()))
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    report = {k: v for k, v in m.items() if k not in ('labels','predictions','covid_probabilities','scan_ids','centres')}
    save_json(report, output / 'test_metrics.json')
    save_json({'pooled_scan_level': m['pooled_scan_level'], 'four_center_macro': m['four_center_macro'],
               'center_macro_average': m['center_macro_average'], 'by_center': m['by_center'],
               'n_models_ensembled': 5, 'ensemble_method': m['ensemble_method']}, output / 'heldout_val_test_metrics.json')
    # Per-fold probability audit is retained separately; headline metrics are always ensemble metrics.
    with open(output / 'test_predictions.csv', 'w', newline='') as f:
        fields = ['scan_id','data_centre','true_label','predicted_label','covid_probability'] + [f'fold_{i+1}_covid_probability' for i in range(5)]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, (sid, y, pred, prob, center) in enumerate(zip(reference_ids, ys, ps, mean_covid_probs, reference_centres)):
            row = {'scan_id': sid, 'data_centre': center, 'true_label': CLASS_NAMES[int(y)],
                   'predicted_label': CLASS_NAMES[int(pred)], 'covid_probability': float(prob)}
            for j in range(5): row[f'fold_{j+1}_covid_probability'] = float(fold_probabilities[j][i])
            w.writerow(row)
    import shutil
    shutil.copy2(output / 'test_predictions.csv', output / 'heldout_val_test_predictions.csv')
    plot_test_center_metrics(m, output)
    print(json.dumps({'pooled_scan_level': m['pooled_scan_level'], 'four_center_macro': m['four_center_macro'],
                      'by_center': m['by_center'], 'n_models_ensembled': 5}, indent=2))
    print('Saved:', output.resolve())

if __name__ == '__main__': main()
