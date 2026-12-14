"""Upload a query and return five exact-L2 matches from the test gallery."""
import argparse
from pathlib import Path
import numpy as np
import torch
import gradio as gr
from PIL import ImageOps
from model import EmbeddingModel
from data import transform
from retrieval import L2Index
from gallery_artifacts import load_gallery

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run',default='runs/baseline')
    a = p.parse_args()
    run = Path(a.run)
    checkpoint = run / 'best.pt'
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    try:
        embeddings, labels, images, classes = load_gallery(
            run / 'gallery.npz', checkpoint, expected_classes=ck.get('classes'),
        )
        index = L2Index(embeddings)
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))
    model = EmbeddingModel(ck['dim']); model.load_state_dict(ck['model']); model.eval()
    if index.gallery.shape[1] != ck['dim']:
        p.error('Gallery embedding size differs from the checkpoint')
    if labels.shape != (len(index.gallery),) or len(images) != len(index.gallery):
        p.error('Gallery images, labels and embeddings must have the same length')
    if classes.ndim != 1 or labels.dtype.kind not in 'iu' or (labels < 0).any() or (labels >= len(classes)).any():
        p.error('Gallery labels must be valid class IDs')
    @torch.no_grad()
    def search(image):
        if image is None:
            return []
        image = ImageOps.exif_transpose(image).convert('RGB').resize((32, 32))
        z = model(transform()(image).unsqueeze(0)).numpy()
        ids,d = index.search(z,5)
        query = z[0].astype(np.float64)
        matches = index.gallery[ids[0]]
        norms = np.linalg.norm(matches, axis=1) * np.linalg.norm(query)
        cosine = np.divide(matches @ query, norms, out=np.zeros(len(matches)), where=norms > 0)
        return [
            (images[j], f"{classes[labels[j]]} | cosine={sim:.4f} | L2={np.sqrt(dist):.4f}")
            for j, dist, sim in zip(ids[0], d[0], cosine)
        ]
    with gr.Blocks() as demo:
        gr.Markdown('# Visual similarity search\nRandom-initialization ResNet-18 trained with triplet learning. Upload an image to search the CIFAR-100 test gallery.')
        q = gr.Image(type='pil',label='Query image')
        results = gr.Gallery(label='Top five matches',columns=5)
        gr.Button('Search').click(search,q,results)
    demo.launch(share=False)

if __name__ == '__main__':
    main()
