"""CPU oracle for the GLM-5.4 video_url integration tests.

Run with the pinned Transformers checkout, GLM54_SNAPSHOT and the real
66-frame 224x168 4 fps CUTEAFD_GLM54_VIDEO clip. Set CUTEAFD_GLM54_CHAT
to the destination JSON file and use those same variables for the Rust tests.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import MethodType, SimpleNamespace

from families.glm54 import model

PINS = {
    "processing_glm5_next.py": "f8a191e75474b1254e2c5787e2dac7fb1a6a3376d13ea11974987dff563092d2",
    "video_processing_glm5_next.py": "9b61459a5aa0c11ff7ea1a64292de285e1e2d047e164f205a6eb780380b234e4",
}


def oracle(snapshot, clip):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers.models.glm5_next.processing_glm5_next import Glm5NextProcessor
    from transformers.models.glm5_next.video_processing_glm5_next import Glm5NextVideoProcessor
    from transformers.utils.chat_template_utils import render_jinja_template
    from transformers.video_utils import VideoMetadata

    model.verify_snapshot_pins(snapshot)
    official, config = model.load_official(snapshot)
    for name, digest in PINS.items():
        if model.sha256(Path(transformers.__file__).parent / "models/glm5_next" / name) != digest:
            raise ValueError(f"GLM-5.4 video source differs from its pin: {name}")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(clip),
                                   "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(66, 168, 224, 3).permute(0, 3, 1, 2)
    meta = VideoMetadata(total_num_frames=66, fps=4., duration=16.5)
    params = json.loads((snapshot / "processor_config.json").read_bytes())["video_processor"]
    video = Glm5NextVideoProcessor(**params)
    meta.frames_indices = video.sample_frames(metadata=meta)
    inputs = video(videos=[frames[meta.frames_indices]], do_sample_frames=False, return_tensors="pt")
    grid = inputs["video_grid_thw"]
    patches = inputs["pixel_values_videos"].bfloat16().contiguous().view(torch.uint8).numpy().tobytes()

    messages = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "unused"}},
                                             {"type": "text", "text": "Describe the clip."}]}]
    template = (snapshot / "chat_template.jinja").read_text()
    prompt = render_jinja_template(conversations=[messages], chat_template=template, add_generation_prompt=True,
                                   enable_thinking=True)[0][0]
    # Invoke the official methods without instantiating the language model.
    owner = SimpleNamespace(config=config, video_processor=video, image_token="<|image|>",
                            image_token_id=config.image_token_id, video_start_id=config.video_start_token_id,
                            video_end_id=config.video_end_token_id)
    owner.replace_frame_token_id = MethodType(Glm5NextProcessor.replace_frame_token_id, owner)
    replacement = Glm5NextProcessor.replace_video_token(owner, {"video_metadata": [meta], "video_grid_thw": grid}, 0)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    ids = tokenizer.encode(prompt.replace("<|video|>", replacement), add_special_tokens=False).ids
    kinds = Glm5NextProcessor.create_mm_token_type_ids(owner, [ids])
    owner.get_vision_position_ids = MethodType(official.GlmLoopModel.get_vision_position_ids, owner)
    pos, delta = official.GlmLoopModel.get_rope_index(owner, torch.tensor([ids]), torch.tensor(kinds), video_grid_thw=grid)
    return dict(clip_sha256=model.sha256(clip), bf16_sha256=hashlib.sha256(patches).hexdigest(), prompt=prompt,
                replacement=replacement, ids=ids, rope=pos[:, 0].T.tolist(), delta=delta.item())


if __name__ == "__main__":
    result = oracle(Path(os.environ["GLM54_SNAPSHOT"]), Path(os.environ["CUTEAFD_GLM54_VIDEO"]))
    Path(os.environ["CUTEAFD_GLM54_CHAT"]).write_text(json.dumps(result))
