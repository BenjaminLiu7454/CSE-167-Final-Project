"""
Save an animated render to a video (.mp4) or animated GIF (.gif).

Self-contained: it does its own linear -> sRGB conversion, so it doesn't need
any changes to image.py and works with any version of the renderer.

Needs:  uv add imageio imageio-ffmpeg

Usage inside a renderer (e.g. at the end of proj() in hw2/hw2.py):

    import video
    ...
    if args.output is None:
        ...                                   # window, unchanged
    elif video.is_video_path(args.output):
        video.save_video(args.output, slang_device, render_frame, final_image,
                         duration=scene.duration, fps=args.fps, seconds=args.seconds)
    else:
        ...                                   # single PNG, unchanged

and in main.py, for the subcommand that renders:

    video.add_arguments(p)                    # adds -fps and -seconds
"""

import numpy as np

VIDEO_EXTENSIONS = ('.mp4', '.gif')


def is_video_path(path):
    """True if the output path should be saved as a video instead of a PNG."""
    return path is not None and path.lower().endswith(VIDEO_EXTENSIONS)


def add_arguments(parser):
    """Add -fps and -seconds options to an argparse (sub)parser."""
    parser.add_argument('-fps', type=float, default=30,
                        help='video frame rate (only used for .mp4/.gif output)')
    parser.add_argument('-seconds', type=float, default=None,
                        help='video length in seconds (default: one full scene loop)')


def to_srgb8(image):
    """Linear float RGBA image (as returned by texture.to_numpy()) -> sRGB uint8 RGB."""
    rgb = np.clip(image[..., :3], 0.0, 1.0)
    rgb = np.where(rgb <= 0.0031308,
                   12.92 * rgb,
                   1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
    return np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_video(path, slang_device, render_frame, image_texture,
               duration, fps=30, seconds=None, start=0.0, quality=8):
    """
    Render frames at times start, start + 1/fps, ... and write them to `path`.

    slang_device   the spy device used by the renderer
    render_frame   the renderer's render_frame(command_encoder, t) function
    image_texture  the texture holding the finished frame (e.g. final_image)
    duration       scene.duration; used when `seconds` is not given
    quality        mp4 only, 0-10 (10 = best, biggest file)
    """
    import imageio.v2 as iio

    seconds = duration if seconds is None else seconds
    n_frames = max(1, int(round(seconds * fps)))

    if path.lower().endswith('.gif'):
        writer = iio.get_writer(path, mode='I', duration=1.0 / fps, loop=0)
    else:
        writer = iio.get_writer(path, fps=fps, codec='libx264',
                                quality=quality, macro_block_size=1)

    try:
        for i in range(n_frames):
            command_encoder = slang_device.create_command_encoder()
            render_frame(command_encoder, start + i / fps)
            slang_device.submit_command_buffer(command_encoder.finish())
            # to_numpy() waits for the GPU to finish this frame
            writer.append_data(to_srgb8(image_texture.to_numpy()))
            print(f'\rframe {i + 1}/{n_frames}', end='', flush=True)
    finally:
        writer.close()
    print(f'\nsaved {path} ({n_frames} frames, {fps:g} fps)')
