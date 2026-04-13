import os
import torch
import numpy as np
import cv2


class PinkBlushOverlay:
    """Webtoon-style pink airbrush overlay on skin areas.
    Simulates the post-processing technique where artists apply
    a soft pink color on an overlay layer with an airbrush tool."""

    ANIME_CASCADE_PATH = os.path.join(
        os.path.dirname(__file__), "..", "ComfyUI_SkinHighlightRemover", "lbpcascade_animeface.xml"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pink_hue": ("INT", {
                    "default": 340,
                    "min": 300,
                    "max": 360,
                    "step": 5,
                    "tooltip": "Pink color hue (300=magenta, 340=pink, 360=red-pink)"
                }),
                "saturation": ("FLOAT", {
                    "default": 0.4,
                    "min": 0.05,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Pink color saturation. Lower = more subtle pastel."
                }),
                "strength": ("FLOAT", {
                    "default": 0.15,
                    "min": 0.0,
                    "max": 0.5,
                    "step": 0.01,
                    "tooltip": "Overall overlay strength. 0.1~0.2 = subtle webtoon look."
                }),
                "blur_radius": ("INT", {
                    "default": 51,
                    "min": 11,
                    "max": 151,
                    "step": 10,
                    "tooltip": "Airbrush softness. Larger = softer/wider spread."
                }),
                "skin_mode": (["anime", "realistic", "both"], {
                    "default": "anime",
                }),
                "body_focus": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "Body skin intensity vs face. 1.0 = full body, 0.0 = face area only."
                }),
                "face_blush": ("FLOAT", {
                    "default": 0.3,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "Face/cheek blush intensity. Adds pink to cheek area."
                }),
                "highlight_boost": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "Extra pink on bright/highlight areas of skin (like webtoon airbrush on highlights)."
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask to limit effect area."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "blush_mask")
    FUNCTION = "process"
    CATEGORY = "image/skin"
    DESCRIPTION = "Webtoon-style pink airbrush overlay on skin. Simulates overlay-layer pink airbrush post-processing."

    def _detect_skin(self, hsv, mode):
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        if mode == "realistic":
            mask = (
                ((h >= 0) & (h <= 25) & (s >= 30) & (s <= 200) & (v >= 60))
                | ((h >= 160) & (h <= 180) & (s >= 30) & (s <= 200) & (v >= 60))
            )
        elif mode == "anime":
            mask = (
                ((h >= 0) & (h <= 40) & (s >= 8) & (s <= 240) & (v >= 60))
                | ((h >= 150) & (h <= 180) & (s >= 8) & (s <= 240) & (v >= 60))
            )
        else:
            mask = (
                ((h >= 0) & (h <= 40) & (s >= 8) & (s <= 240) & (v >= 50))
                | ((h >= 150) & (h <= 180) & (s >= 8) & (s <= 240) & (v >= 50))
            )
        skin = mask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel, iterations=1)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=3)
        return skin

    def _detect_faces(self, img_rgb):
        h_img, w_img = img_rgb.shape[:2]
        face_regions = []
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        faces = ()

        if os.path.exists(self.ANIME_CASCADE_PATH):
            cascade = cv2.CascadeClassifier(self.ANIME_CASCADE_PATH)
            if not cascade.empty():
                faces = cascade.detectMultiScale(
                    gray_eq, scaleFactor=1.05, minNeighbors=3,
                    minSize=(int(w_img * 0.04), int(h_img * 0.04))
                )

        if len(faces) == 0:
            haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(haar_path)
            faces = cascade.detectMultiScale(
                gray_eq, scaleFactor=1.05, minNeighbors=2,
                minSize=(int(w_img * 0.04), int(h_img * 0.04))
            )

        for (x, y, fw, fh) in faces:
            face_regions.append((x, y, fw, fh))

        return face_regions

    def _overlay_blend(self, base, overlay):
        """Overlay blending mode: same as Photoshop/Clip Studio overlay layer."""
        base_f = base / 255.0
        overlay_f = overlay / 255.0
        # Overlay formula: if base < 0.5: 2*base*overlay, else: 1 - 2*(1-base)*(1-overlay)
        result = np.where(
            base_f < 0.5,
            2.0 * base_f * overlay_f,
            1.0 - 2.0 * (1.0 - base_f) * (1.0 - overlay_f)
        )
        return (result * 255).astype(np.uint8)

    def process(self, image, pink_hue, saturation, strength, blur_radius,
                skin_mode, body_focus, face_blush, highlight_boost, mask=None):
        results = []
        masks = []

        for i in range(image.shape[0]):
            img_np = (image[i].cpu().numpy() * 255).astype(np.uint8)
            h_img, w_img = img_np.shape[:2]
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)

            # 1. Detect skin
            skin_mask = self._detect_skin(hsv, skin_mode)
            skin_float = skin_mask.astype(np.float32) / 255.0

            # Smooth skin mask edges for soft airbrush feel
            blur_size = blur_radius | 1
            skin_soft = cv2.GaussianBlur(skin_float, (blur_size, blur_size), 0)

            # 2. Detect faces
            face_regions = self._detect_faces(img_np)

            # Create face mask and body mask
            face_mask = np.zeros((h_img, w_img), dtype=np.float32)
            cheek_mask = np.zeros((h_img, w_img), dtype=np.float32)

            for (x, y, fw, fh) in face_regions:
                # Full face ellipse
                cx, cy = x + fw // 2, y + fh // 2
                axes = (int(fw * 0.6), int(fh * 0.6))
                temp = np.zeros((h_img, w_img), dtype=np.uint8)
                cv2.ellipse(temp, (cx, cy), axes, 0, 0, 360, 255, -1)
                face_mask = np.maximum(face_mask, temp.astype(np.float32) / 255.0)

                # Cheek areas (lower half of face, left and right)
                cheek_y = cy + int(fh * 0.05)
                cheek_r = int(fw * 0.22)
                # Left cheek
                cheek_lx = cx - int(fw * 0.25)
                temp_c = np.zeros((h_img, w_img), dtype=np.uint8)
                cv2.circle(temp_c, (cheek_lx, cheek_y), cheek_r, 255, -1)
                # Right cheek
                cheek_rx = cx + int(fw * 0.25)
                cv2.circle(temp_c, (cheek_rx, cheek_y), cheek_r, 255, -1)
                cheek_mask = np.maximum(cheek_mask, temp_c.astype(np.float32) / 255.0)

            face_mask = cv2.GaussianBlur(face_mask, (blur_size, blur_size), 0)
            cheek_mask = cv2.GaussianBlur(cheek_mask, (blur_size, blur_size), 0)

            # Body = skin minus face
            body_mask = np.clip(skin_soft - face_mask, 0, 1)

            # 3. Highlight detection on skin (brighter areas get more pink)
            v_channel = hsv[:, :, 2].astype(np.float32) / 255.0
            highlight_map = np.clip((v_channel - 0.5) / 0.4, 0, 1) * skin_soft

            # 4. Build combined intensity mask
            intensity = np.zeros((h_img, w_img), dtype=np.float32)
            # Body skin
            intensity += body_mask * body_focus
            # Face blush (cheeks)
            intensity += cheek_mask * face_blush
            # Highlight boost
            intensity += highlight_map * highlight_boost
            # Clamp
            intensity = np.clip(intensity, 0, 1)

            # Keep within skin area
            intensity = intensity * skin_soft

            # Extra smoothing for airbrush feel
            intensity = cv2.GaussianBlur(intensity, (blur_size, blur_size), 0)

            # 5. Optional external mask
            if mask is not None:
                if len(mask.shape) == 3:
                    ext_mask = mask[i].cpu().numpy()
                else:
                    ext_mask = mask.cpu().numpy()
                ext_resized = cv2.resize(ext_mask.astype(np.float32), (w_img, h_img))
                intensity = intensity * ext_resized

            # 6. Create pink overlay color
            # Convert hue from 0-360 to RGB
            hue_normalized = (pink_hue % 360) / 2.0  # OpenCV hue is 0-180
            pink_hsv = np.array([[[int(hue_normalized), int(saturation * 255), 220]]], dtype=np.uint8)
            pink_rgb = cv2.cvtColor(pink_hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float64)

            # Create full pink layer
            pink_layer = np.full_like(img_np, pink_rgb, dtype=np.uint8)

            # 7. Overlay blend
            overlaid = self._overlay_blend(img_np, pink_layer)

            # 8. Mix based on intensity and strength
            effect_mask = (intensity * strength)[:, :, np.newaxis]
            result = img_np.astype(np.float64) * (1.0 - effect_mask) + overlaid.astype(np.float64) * effect_mask
            result = np.clip(result, 0, 255).astype(np.uint8)

            result_tensor = torch.from_numpy(result.astype(np.float32) / 255.0)
            mask_tensor = torch.from_numpy(intensity)

            results.append(result_tensor)
            masks.append(mask_tensor)

        return (torch.stack(results), torch.stack(masks))


NODE_CLASS_MAPPINGS = {
    "PinkBlushOverlay": PinkBlushOverlay,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PinkBlushOverlay": "Pink Blush Overlay",
}
