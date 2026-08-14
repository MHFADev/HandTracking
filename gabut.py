import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import time
import math
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
import random

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Global configuration settings"""
    CAMERA_INDEX = 1  # Change this to your Phone Link camera index
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    FPS_TARGET = 30
    MIN_DETECTION_CONFIDENCE = 0.5  # Lowered for better detection
    MIN_TRACKING_CONFIDENCE = 0.3   # Lowered for better tracking
    SMOOTHING_FACTOR = 0.7  # Increased for smoother tracking
    PINCH_THRESHOLD = 0.05
    GESTURE_COOLDOWN = 0.8
    FINGER_MOVEMENT_THRESHOLD = 40  # Lowered for more responsive gestures
    MIN_QUAD_AREA = 8000  # Lowered for easier detection
    AUTO_FILTER_CHANGE_INTERVAL = 3.0  # Seconds between auto filter changes
    DISTANCE_THRESHOLD = 150  # Distance threshold for camera proximity gesture

# ============================================================================
# CAMERA MANAGER
# ============================================================================

class CameraManager:
    """Handles video capture and frame reading with enhanced settings"""
    
    def __init__(self, camera_index: int = Config.CAMERA_INDEX):
        self.camera_index = camera_index
        self.cap = None
        
    def start(self) -> bool:
        """Initialize the camera capture with optimized settings"""
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_ANY)
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, Config.FPS_TARGET)
        
        # Camera settings for bright environments
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure
        self.cap.set(cv2.CAP_PROP_EXPOSURE, -4)  # Reduce exposure for bright conditions
        self.cap.set(cv2.CAP_PROP_BRIGHTNESS, 128)  # Balanced brightness
        self.cap.set(cv2.CAP_PROP_CONTRAST, 128)  # Balanced contrast
        self.cap.set(cv2.CAP_PROP_SATURATION, 128)  # Balanced saturation
        self.cap.set(cv2.CAP_PROP_GAIN, 0)  # Reduce gain for bright conditions
        
        return self.cap.isOpened()
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame with preprocessing for better hand detection"""
        if self.cap is None:
            return False, None
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)  # Mirror for natural interaction
            
            # Apply CLAHE for better contrast in bright conditions
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            
            # Reduce brightness if too bright
            avg_brightness = np.mean(frame)
            if avg_brightness > 180:
                frame = cv2.convertScaleAbs(frame, alpha=0.8, beta=-30)
            
        return ret, frame
    
    def release(self):
        """Release the camera resource"""
        if self.cap:
            self.cap.release()

# ============================================================================
# HAND TRACKER
# ============================================================================

class HandTracker:
    """MediaPipe hand tracking with enhanced responsiveness"""
    
    def __init__(self):
        base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=Config.MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=Config.MIN_TRACKING_CONFIDENCE,
            min_tracking_confidence=Config.MIN_TRACKING_CONFIDENCE
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        
        # Enhanced smoothing
        self.landmark_history = {}
        self.smoothing_factor = Config.SMOOTHING_FACTOR
        
        # Finger tracking
        self.finger_history = {'left_ring': deque(maxlen=10), 'right_ring': deque(maxlen=10),
                              'left_pinky': deque(maxlen=10), 'right_pinky': deque(maxlen=10)}
        self.last_gesture_time = 0
        
        # Lost tracking recovery
        self.last_valid_landmarks = {'left': None, 'right': None}
        self.tracking_lost_frames = {'left': 0, 'right': 0}
        self.max_lost_frames = 5  # Frames to maintain last position
        
    def process_frame(self, frame: np.ndarray, timestamp_ms: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Process frame with enhanced stability"""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        
        left_hand = None
        right_hand = None
        
        if results.hand_landmarks:
            for hand_landmarks, handedness in zip(
                results.hand_landmarks, 
                results.handedness
            ):
                label = handedness[0].category_name.lower()
                landmarks = self._extract_landmarks(hand_landmarks)
                
                if label == 'left':
                    left_hand = landmarks
                    self.last_valid_landmarks['left'] = landmarks
                    self.tracking_lost_frames['left'] = 0
                elif label == 'right':
                    right_hand = landmarks
                    self.last_valid_landmarks['right'] = landmarks
                    self.tracking_lost_frames['right'] = 0
        
        # Handle lost tracking with interpolation
        if left_hand is None and self.last_valid_landmarks['left'] is not None:
            self.tracking_lost_frames['left'] += 1
            if self.tracking_lost_frames['left'] < self.max_lost_frames:
                left_hand = self.last_valid_landmarks['left']
        
        if right_hand is None and self.last_valid_landmarks['right'] is not None:
            self.tracking_lost_frames['right'] += 1
            if self.tracking_lost_frames['right'] < self.max_lost_frames:
                right_hand = self.last_valid_landmarks['right']
        
        # Apply smoothing
        left_hand = self._smooth_landmarks('left', left_hand)
        right_hand = self._smooth_landmarks('right', right_hand)
        
        return left_hand, right_hand
    
    def _extract_landmarks(self, hand_landmarks) -> np.ndarray:
        """Extract normalized landmark coordinates"""
        landmarks = []
        for lm in hand_landmarks:
            landmarks.append([lm.x, lm.y, lm.z])
        return np.array(landmarks)
    
    def _smooth_landmarks(self, hand_type: str, landmarks: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Apply temporal smoothing to landmarks"""
        if landmarks is None:
            return None
        
        if hand_type not in self.landmark_history:
            self.landmark_history[hand_type] = landmarks
            return landmarks
        
        prev_landmarks = self.landmark_history[hand_type]
        smoothed = prev_landmarks * (1 - self.smoothing_factor) + landmarks * self.smoothing_factor
        self.landmark_history[hand_type] = smoothed
        
        return smoothed
    
    def get_finger_positions(self, landmarks: np.ndarray, frame_shape: Tuple[int, int]) -> Dict[str, Tuple[int, int]]:
        """Get pixel positions of specific finger landmarks"""
        if landmarks is None:
            return {}
            
        h, w = frame_shape[:2]
        positions = {
            'thumb_tip': (int(landmarks[4][0] * w), int(landmarks[4][1] * h)),
            'index_tip': (int(landmarks[8][0] * w), int(landmarks[8][1] * h)),
            'middle_tip': (int(landmarks[12][0] * w), int(landmarks[12][1] * h)),
            'ring_tip': (int(landmarks[16][0] * w), int(landmarks[16][1] * h)),
            'ring_mcp': (int(landmarks[13][0] * w), int(landmarks[13][1] * h)),
            'pinky_tip': (int(landmarks[20][0] * w), int(landmarks[20][1] * h)),
            'pinky_mcp': (int(landmarks[17][0] * w), int(landmarks[17][1] * h)),
            'wrist': (int(landmarks[0][0] * w), int(landmarks[0][1] * h)),
        }
        return positions
    
    def detect_finger_movement(self, hand_type: str) -> Optional[str]:
        """Detect finger movement with enhanced sensitivity"""
        ring_history = self.finger_history.get(f'{hand_type}_ring', deque())
        pinky_history = self.finger_history.get(f'{hand_type}_pinky', deque())
        
        if len(ring_history) < 5 or len(pinky_history) < 5:
            return None
        
        ring_start = ring_history[0]
        ring_end = ring_history[-1]
        pinky_start = pinky_history[0]
        pinky_end = pinky_history[-1]
        
        ring_vertical = ring_end[1] - ring_start[1]
        pinky_vertical = pinky_end[1] - pinky_start[1]
        
        start_distance = math.sqrt((ring_start[0] - pinky_start[0])**2 + 
                                  (ring_start[1] - pinky_start[1])**2)
        end_distance = math.sqrt((ring_end[0] - pinky_end[0])**2 + 
                                (ring_end[1] - pinky_end[1])**2)
        
        distance_change = end_distance - start_distance
        
        if abs(ring_vertical) > Config.FINGER_MOVEMENT_THRESHOLD or \
           abs(distance_change) > Config.FINGER_MOVEMENT_THRESHOLD:
            if abs(ring_vertical) > abs(pinky_vertical):
                if ring_vertical > 0:
                    return 'next'
                else:
                    return 'previous'
            elif abs(distance_change) > Config.FINGER_MOVEMENT_THRESHOLD:
                if distance_change > 0:
                    return 'next'
                else:
                    return 'previous'
        
        return None
    
    def update_finger_tracking(self, left_hand: Optional[np.ndarray], 
                              right_hand: Optional[np.ndarray],
                              frame_shape: Tuple[int, int]):
        """Update finger position history"""
        if left_hand is not None:
            positions = self.get_finger_positions(left_hand, frame_shape)
            if 'ring_tip' in positions:
                self.finger_history['left_ring'].append(positions['ring_tip'])
            if 'pinky_tip' in positions:
                self.finger_history['left_pinky'].append(positions['pinky_tip'])
                
        if right_hand is not None:
            positions = self.get_finger_positions(right_hand, frame_shape)
            if 'ring_tip' in positions:
                self.finger_history['right_ring'].append(positions['ring_tip'])
            if 'pinky_tip' in positions:
                self.finger_history['right_pinky'].append(positions['pinky_tip'])

# ============================================================================
# PARTICLE SYSTEM
# ============================================================================

class ParticleSystem:
    """Enhanced particle system for visual effects"""
    
    def __init__(self, max_particles=300):
        self.max_particles = max_particles
        self.particles = []
        
    def spawn_particles(self, center, count=10, color=(255, 255, 255)):
        """Spawn particles at a location with varied properties"""
        for _ in range(count):
            if len(self.particles) < self.max_particles:
                particle = {
                    'pos': list(center),
                    'vel': [random.uniform(-5, 5), random.uniform(-5, 5)],
                    'life': random.uniform(30, 80),
                    'max_life': 80,
                    'color': color,
                    'size': random.uniform(2, 8),
                    'rotation': random.uniform(0, 360),
                    'rotation_speed': random.uniform(-5, 5)
                }
                self.particles.append(particle)
    
    def update(self):
        """Update particles with enhanced physics"""
        for particle in self.particles[:]:
            particle['pos'][0] += particle['vel'][0]
            particle['pos'][1] += particle['vel'][1]
            particle['life'] -= 1
            particle['rotation'] += particle['rotation_speed']
            
            # Add slight gravity and drag
            particle['vel'][1] += 0.1
            particle['vel'][0] *= 0.98
            particle['vel'][1] *= 0.98
            
            if particle['life'] <= 0:
                self.particles.remove(particle)
    
    def draw(self, frame):
        """Draw particles with rotation support"""
        for particle in self.particles:
            alpha = particle['life'] / particle['max_life']
            color = tuple(int(c * alpha) for c in particle['color'])
            pos = (int(particle['pos'][0]), int(particle['pos'][1]))
            
            if particle['size'] > 4:
                # Draw rotated rectangle for larger particles
                angle = particle['rotation']
                size = int(particle['size'])
                # Create rectangle points
                rect_points = np.array([
                    [pos[0] - size, pos[1] - size],
                    [pos[0] + size, pos[1] - size],
                    [pos[0] + size, pos[1] + size],
                    [pos[0] - size, pos[1] + size]
                ], dtype=np.float32)
                
                # Rotate rectangle
                M = cv2.getRotationMatrix2D((pos[0], pos[1]), angle, 1)
                rotated_points = cv2.transform(rect_points.reshape(1, -1, 2), M).reshape(-1, 2)
                rotated_points = rotated_points.astype(np.int32)
                
                cv2.fillPoly(frame, [rotated_points], color)
            else:
                cv2.circle(frame, pos, int(particle['size']), color, -1)

# ============================================================================
# FILTER ENGINE (With 20 filters)
# ============================================================================

class FilterEngine:
    """Contains 20 animated filters"""
    
    def __init__(self):
        self.filter_names = [
            "NEON CYBERPUNK",      # 0
            "HOLOGRAPHIC",         # 1
            "THERMAL VISION",      # 2
            "MATRIX RAIN",         # 3
            "GLITCH ART",          # 4
            "SYNTHWAVE",           # 5
            "PENCIL SKETCH",       # 6
            "PIXELATE",            # 7
            "INVERTED",            # 8
            "STEEL",               # 9
            "FIRE PARTICLES",      # 10
            "WATER REFLECTION",    # 11
            "COSMIC DUST",         # 12
            "LIGHT TRAILS",        # 13
            "DREAM BLUR",          # 14
            "VINTAGE FILM",        # 15
            "NEON WIREFRAME",      # 16
            "PARTICLE STORM",      # 17
            "KALEIDOSCOPE",        # 18
            "AURORA BOREALIS",     # 19
        ]
        self.current_filter_index = 0
        self.matrix_rain = self._init_matrix_rain()
        self.filter_animation_time = 0
        self.particle_system = ParticleSystem()
        
    def _init_matrix_rain(self):
        """Initialize matrix rain effect"""
        columns = Config.FRAME_WIDTH // 20
        drops = np.zeros(columns, dtype=int)
        return drops
    
    def apply_filter(self, frame: np.ndarray, filter_index: int) -> np.ndarray:
        """Apply the selected filter"""
        self.filter_animation_time += 0.1
        self.particle_system.update()
        
        if filter_index == 0:
            return self._neon_cyberpunk(frame)
        elif filter_index == 1:
            return self._holographic(frame)
        elif filter_index == 2:
            return self._thermal_vision(frame)
        elif filter_index == 3:
            return self._matrix_rain_effect(frame)
        elif filter_index == 4:
            return self._glitch_art(frame)
        elif filter_index == 5:
            return self._synthwave(frame)
        elif filter_index == 6:
            return self._pencil_sketch(frame)
        elif filter_index == 7:
            return self._pixelate(frame)
        elif filter_index == 8:
            return self._inverted(frame)
        elif filter_index == 9:
            return self._steel_effect(frame)
        elif filter_index == 10:
            return self._fire_particles(frame)
        elif filter_index == 11:
            return self._water_reflection(frame)
        elif filter_index == 12:
            return self._cosmic_dust(frame)
        elif filter_index == 13:
            return self._light_trails(frame)
        elif filter_index == 14:
            return self._dream_blur(frame)
        elif filter_index == 15:
            return self._vintage_film(frame)
        elif filter_index == 16:
            return self._neon_wireframe(frame)
        elif filter_index == 17:
            return self._particle_storm(frame)
        elif filter_index == 18:
            return self._kaleidoscope(frame)
        elif filter_index == 19:
            return self._aurora_borealis(frame)
        
        return frame
    
    def _neon_cyberpunk(self, frame: np.ndarray) -> np.ndarray:
        """Neon edge detection with particles"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        neon = np.zeros_like(frame)
        neon[:, :, 0] = edges
        neon[:, :, 2] = edges
        
        kernel = np.ones((5, 5), np.uint8)
        neon_dilated = cv2.dilate(neon, kernel, iterations=1)
        
        pulse = (math.sin(self.filter_animation_time * 2) + 1) / 2
        result = cv2.addWeighted(frame, 0.3, neon_dilated, 0.5 + pulse * 0.3, 0)
        
        if random.random() > 0.9:
            y, x = np.where(edges > 200)
            if len(y) > 0:
                idx = random.randint(0, len(y) - 1)
                self.particle_system.spawn_particles((x[idx], y[idx]), 2, (0, 255, 255))
        
        self.particle_system.draw(result)
        return result
    
    def _holographic(self, frame: np.ndarray) -> np.ndarray:
        """Iridescent holographic effect"""
        gradient = np.zeros_like(frame)
        for i in range(frame.shape[1]):
            hue = int(180 * (i + self.filter_animation_time * 20) / frame.shape[1]) % 180
            gradient[:, i, :] = [hue, 255, 255]
        
        gradient_bgr = cv2.cvtColor(gradient, cv2.COLOR_HSV2BGR)
        hologram = cv2.addWeighted(frame, 0.4, gradient_bgr, 0.6, 0)
        
        if random.random() > 0.7:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), random.randint(0, frame.shape[0])),
                1, (255, 255, 255)
            )
        self.particle_system.draw(hologram)
        
        return hologram
    
    def _thermal_vision(self, frame: np.ndarray) -> np.ndarray:
        """Thermal vision with heat particles"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        
        noise = np.random.normal(0, 15, frame.shape).astype(np.uint8)
        thermal = cv2.add(thermal, noise)
        
        if random.random() > 0.8:
            hot_spots = np.where(gray > 200)
            if len(hot_spots[0]) > 0:
                idx = random.randint(0, len(hot_spots[0]) - 1)
                self.particle_system.spawn_particles(
                    (hot_spots[1][idx], hot_spots[0][idx]), 3, (0, 165, 255)
                )
        self.particle_system.draw(thermal)
        
        return thermal
    
    def _matrix_rain_effect(self, frame: np.ndarray) -> np.ndarray:
        """Matrix digital rain"""
        matrix = np.zeros_like(frame)
        
        for i in range(len(self.matrix_rain)):
            if self.matrix_rain[i] == 0 and random.random() > 0.98:
                self.matrix_rain[i] = random.randint(0, Config.FRAME_HEIGHT // 20)
            
            if self.matrix_rain[i] > 0:
                y = self.matrix_rain[i] * 20
                cv2.putText(matrix, str(random.randint(0, 9)), 
                          (i * 20, y), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.5, (0, 255, 0), 1)
                self.matrix_rain[i] -= 1
        
        result = cv2.addWeighted(frame, 0.2, matrix, 0.8, 0)
        return result
    
    def _glitch_art(self, frame: np.ndarray) -> np.ndarray:
        """Glitch art effect"""
        b, g, r = cv2.split(frame)
        
        offset = int(5 + 5 * math.sin(self.filter_animation_time))
        M = np.float32([[1, 0, offset], [0, 1, 0]])
        b_shifted = cv2.warpAffine(b, M, (frame.shape[1], frame.shape[0]))
        
        M = np.float32([[1, 0, -offset], [0, 1, 0]])
        r_shifted = cv2.warpAffine(r, M, (frame.shape[1], frame.shape[0]))
        
        glitched = cv2.merge([b_shifted, g, r_shifted])
        
        if random.random() > 0.6:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), random.randint(0, frame.shape[0])),
                5, (255, 0, 0)
            )
        self.particle_system.draw(glitched)
        
        return glitched
    
    def _synthwave(self, frame: np.ndarray) -> np.ndarray:
        """Synthwave effect"""
        grid = np.zeros_like(frame)
        offset = int(self.filter_animation_time * 10) % 50
        
        for y in range(-50, frame.shape[0] + 50, 50):
            cv2.line(grid, (0, y + offset), (frame.shape[1], y + offset), (255, 0, 255), 1)
        
        for x in range(0, frame.shape[1], 50):
            cv2.line(grid, (x, 0), (x, frame.shape[0]), (0, 255, 255), 1)
        
        horizon = frame.shape[0] // 3
        grid[:horizon, :, :] = 0
        
        kernel = np.ones((3, 3), np.uint8)
        grid = cv2.dilate(grid, kernel, iterations=1)
        
        result = cv2.addWeighted(frame, 0.5, grid, 0.5, 0)
        
        if random.random() > 0.85:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), frame.shape[0]),
                2, (255, 0, 255)
            )
        self.particle_system.draw(result)
        
        return result
    
    def _pencil_sketch(self, frame: np.ndarray) -> np.ndarray:
        """Pencil sketch effect"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inv_gray = 255 - gray
        blur = cv2.GaussianBlur(inv_gray, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    
    def _pixelate(self, frame: np.ndarray) -> np.ndarray:
        """Pixelate effect"""
        h, w = frame.shape[:2]
        pixel_size = 10
        temp = cv2.resize(frame, (w//pixel_size, h//pixel_size), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
    
    def _inverted(self, frame: np.ndarray) -> np.ndarray:
        """Inverted effect"""
        inverted = 255 - frame
        pulse = (math.sin(self.filter_animation_time * 2) + 1) / 4
        return cv2.addWeighted(inverted, 1 - pulse, frame, pulse, 0)
    
    def _steel_effect(self, frame: np.ndarray) -> np.ndarray:
        """Steel effect"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        metallic = cv2.applyColorMap(gray, cv2.COLORMAP_BONE)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        metallic[:, :, 2] = cv2.add(metallic[:, :, 2], edges)
        return metallic
    
    def _fire_particles(self, frame: np.ndarray) -> np.ndarray:
        """Fire particles effect"""
        h, w = frame.shape[:2]
        map_x = np.zeros((h, w), np.float32)
        map_y = np.zeros((h, w), np.float32)
        
        for y in range(h):
            for x in range(w):
                map_x[y, x] = x + 5 * math.sin(y / 30 + self.filter_animation_time)
                map_y[y, x] = y + 5 * math.cos(x / 30 + self.filter_animation_time)
        
        distorted = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
        
        if random.random() > 0.5:
            self.particle_system.spawn_particles(
                (random.randint(0, w), h), 3, (0, 140, 255)
            )
        self.particle_system.draw(distorted)
        
        orange_tint = np.zeros_like(frame)
        orange_tint[:, :, 0] = 50
        orange_tint[:, :, 1] = 30
        return cv2.addWeighted(distorted, 0.9, orange_tint, 0.1, 0)
    
    def _water_reflection(self, frame: np.ndarray) -> np.ndarray:
        """Water reflection effect"""
        h, w = frame.shape[:2]
        
        map_x = np.zeros((h, w), np.float32)
        map_y = np.zeros((h, w), np.float32)
        
        for y in range(h):
            for x in range(w):
                ripple = 5 * math.sin((x + self.filter_animation_time * 20) / 50)
                map_x[y, x] = x
                map_y[y, x] = y + ripple
        
        rippled = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
        
        if random.random() > 0.8:
            self.particle_system.spawn_particles(
                (random.randint(0, w), random.randint(0, h)),
                2, (255, 255, 255)
            )
        self.particle_system.draw(rippled)
        
        blue_tint = np.zeros_like(frame)
        blue_tint[:, :, 0] = 50
        return cv2.addWeighted(rippled, 0.9, blue_tint, 0.1, 0)
    
    def _cosmic_dust(self, frame: np.ndarray) -> np.ndarray:
        """Cosmic dust effect"""
        nebula = cv2.GaussianBlur(frame, (15, 15), 0)
        nebula = cv2.applyColorMap(
            cv2.cvtColor(nebula, cv2.COLOR_BGR2GRAY), 
            cv2.COLORMAP_COOL
        )
        
        result = cv2.addWeighted(frame, 0.3, nebula, 0.7, 0)
        
        if random.random() > 0.6:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), random.randint(0, frame.shape[0])),
                1, (255, 255, 255)
            )
        self.particle_system.draw(result)
        
        return result
    
    def _light_trails(self, frame: np.ndarray) -> np.ndarray:
        """Light trails effect"""
        kernel_size = 15
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        kernel /= kernel_size
        
        motion_blur = cv2.filter2D(frame, -1, kernel)
        
        if random.random() > 0.7:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), random.randint(0, frame.shape[0])),
                3, (255, 255, 0)
            )
        self.particle_system.draw(motion_blur)
        
        return motion_blur
    
    def _dream_blur(self, frame: np.ndarray) -> np.ndarray:
        """Dream blur effect"""
        blur = cv2.GaussianBlur(frame, (21, 21), 0)
        soft = cv2.addWeighted(frame, 0.5, blur, 0.5, 0)
        
        if random.random() > 0.5:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), random.randint(0, frame.shape[0])),
                2, (255, 200, 200)
            )
        self.particle_system.draw(soft)
        
        return soft
    
    def _vintage_film(self, frame: np.ndarray) -> np.ndarray:
        """Vintage film effect"""
        sepia = np.array([[0.272, 0.534, 0.131],
                         [0.349, 0.686, 0.168],
                         [0.393, 0.769, 0.189]])
        vintage = cv2.transform(frame, sepia)
        
        noise = np.random.normal(0, 10, frame.shape).astype(np.uint8)
        vintage = cv2.add(vintage, noise)
        
        if random.random() > 0.95:
            x = random.randint(0, frame.shape[1] - 1)
            cv2.line(vintage, (x, 0), (x, frame.shape[0]), (200, 200, 200), 1)
        
        return vintage
    
    def _neon_wireframe(self, frame: np.ndarray) -> np.ndarray:
        """Neon wireframe effect"""
        edges = cv2.Canny(frame, 100, 200)
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        edges_colored[:, :, 0] = 0
        edges_colored[:, :, 1] = 255
        edges_colored[:, :, 2] = 0
        
        result = cv2.addWeighted(frame, 0.3, edges_colored, 0.7, 0)
        
        if random.random() > 0.8:
            y, x = np.where(edges > 100)
            if len(y) > 0:
                idx = random.randint(0, len(y) - 1)
                self.particle_system.spawn_particles((x[idx], y[idx]), 2, (0, 255, 0))
        self.particle_system.draw(result)
        
        return result
    
    def _particle_storm(self, frame: np.ndarray) -> np.ndarray:
        """Particle storm effect"""
        storm = frame.copy()
        
        if random.random() > 0.3:
            center_x = frame.shape[1] // 2
            center_y = frame.shape[0] // 2
            self.particle_system.spawn_particles(
                (center_x + random.randint(-100, 100), 
                 center_y + random.randint(-100, 100)),
                10, (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            )
        
        self.particle_system.draw(storm)
        
        return cv2.GaussianBlur(storm, (3, 3), 0)
    
    def _kaleidoscope(self, frame: np.ndarray) -> np.ndarray:
        """Kaleidoscope effect"""
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        segments = 8
        angle_step = 360 / segments
        
        kaleido = np.zeros_like(frame)
        
        for i in range(segments):
            angle = i * angle_step + self.filter_animation_time * 10
            M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1)
            rotated = cv2.warpAffine(frame, M, (w, h))
            
            mask = np.zeros((h, w), np.uint8)
            pt1 = (center_x, center_y)
            pt2 = (int(center_x + 1000 * math.cos(math.radians(angle))), 
                  int(center_y + 1000 * math.sin(math.radians(angle))))
            pt3 = (int(center_x + 1000 * math.cos(math.radians(angle + angle_step))), 
                  int(center_y + 1000 * math.sin(math.radians(angle + angle_step))))
            
            triangle = np.array([pt1, pt2, pt3], np.int32)
            cv2.fillPoly(mask, [triangle], 255)
            
            kaleido = cv2.bitwise_or(kaleido, cv2.bitwise_and(rotated, rotated, mask=mask))
        
        return cv2.addWeighted(frame, 0.3, kaleido, 0.7, 0)
    
    def _aurora_borealis(self, frame: np.ndarray) -> np.ndarray:
        """Aurora borealis effect"""
        aurora = np.zeros_like(frame)
        
        for i in range(5):
            offset = i * 50 + int(self.filter_animation_time * 30)
            for x in range(frame.shape[1]):
                y = int(frame.shape[0] * 0.3 + 
                       100 * math.sin(x / 200 + self.filter_animation_time + i))
                if y < frame.shape[0]:
                    hue = int(120 + 30 * i)
                    color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), 
                                       cv2.COLOR_HSV2BGR)[0][0].tolist()
                    cv2.circle(aurora, (x, y), 20, color, -1)
        
        aurora = cv2.GaussianBlur(aurora, (21, 21), 0)
        
        result = cv2.addWeighted(frame, 0.5, aurora, 0.5, 0)
        
        if random.random() > 0.7:
            self.particle_system.spawn_particles(
                (random.randint(0, frame.shape[1]), random.randint(0, int(frame.shape[0] * 0.5))),
                2, (0, 255, 0)
            )
        self.particle_system.draw(result)
        
        return result

# ============================================================================
# FILTER DISPLAY REGION
# ============================================================================

class FilterDisplayRegion:
    """Manages the quadrilateral region for filter display"""
    
    def __init__(self):
        self.quad_points = None
        self.is_valid = False
        self.animation_alpha = 0.0
        self.target_alpha = 0.0
        self.last_distance = None
        self.distance_history = deque(maxlen=5)
        
    def update_quad(self, left_thumb: Tuple[int, int], left_index: Tuple[int, int],
                   right_thumb: Tuple[int, int], right_index: Tuple[int, int]):
        """Update the quadrilateral points from finger positions"""
        points = np.array([
            left_index,
            right_index,
            right_thumb,
            left_thumb
        ], dtype=np.int32)
        
        area = cv2.contourArea(points)
        if area > Config.MIN_QUAD_AREA:
            self.quad_points = points
            self.is_valid = True
            self.target_alpha = 1.0
        else:
            self.is_valid = False
            self.target_alpha = 0.0
        
        self.animation_alpha += (self.target_alpha - self.animation_alpha) * 0.3
    
    def detect_proximity_gesture(self) -> Optional[str]:
        """Detect if the quad is moving towards or away from camera"""
        if not self.is_valid or self.quad_points is None:
            self.last_distance = None
            self.distance_history.clear()
            return None
        
        # Calculate average distance between opposite corners
        diagonal1 = np.linalg.norm(self.quad_points[0] - self.quad_points[2])
        diagonal2 = np.linalg.norm(self.quad_points[1] - self.quad_points[3])
        avg_distance = (diagonal1 + diagonal2) / 2
        
        self.distance_history.append(avg_distance)
        
        if self.last_distance is not None:
            distance_change = avg_distance - self.last_distance
            
            if abs(distance_change) > Config.DISTANCE_THRESHOLD:
                if distance_change > 0:
                    # Quad is getting larger (moving towards camera)
                    self.last_distance = avg_distance
                    self.distance_history.clear()
                    return 'next'
                else:
                    # Quad is getting smaller (moving away from camera)
                    self.last_distance = avg_distance
                    self.distance_history.clear()
                    return 'previous'
        
        self.last_distance = avg_distance
        return None
    
    def apply_filter_in_region(self, frame: np.ndarray, filter_engine: FilterEngine, 
                              filter_index: int) -> np.ndarray:
        """Apply filter only within the quadrilateral region"""
        if not self.is_valid or self.quad_points is None:
            return frame
        
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [self.quad_points], 255)
        
        filtered_frame = filter_engine.apply_filter(frame, filter_index)
        
        result = frame.copy()
        mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
        result = (filtered_frame * mask_3channel + frame * (1 - mask_3channel)).astype(np.uint8)
        
        if self.animation_alpha < 1.0:
            result = cv2.addWeighted(result, self.animation_alpha, 
                                    frame, 1 - self.animation_alpha, 0)
        
        return result
    
    def draw_quad_outline(self, frame: np.ndarray):
        """Draw the quadrilateral outline with black lines"""
        if not self.is_valid or self.quad_points is None:
            return
        
        cv2.polylines(frame, [self.quad_points], True, (0, 0, 0), 3)
        
        for point in self.quad_points:
            cv2.circle(frame, tuple(point), 5, (0, 0, 0), -1)
            cv2.circle(frame, tuple(point), 7, (0, 0, 0), 2)

# ============================================================================
# MAIN APPLICATION
# ============================================================================

class MainApp:
    """Main application orchestrator"""
    
    def __init__(self):
        self.camera = CameraManager()
        self.tracker = HandTracker()
        self.filters = FilterEngine()
        self.display_region = FilterDisplayRegion()
        
        self.current_filter = 0
        self.last_gesture_time = 0
        self.frame_count = 0
        self.last_auto_change_time = time.time()
        self.last_proximity_time = 0
        
    def run(self):
        """Main application loop"""
        if not self.camera.start():
            print("Error: Could not start camera")
            return
            
        print("=== Finger Frame Filter System ===")
        print("Controls:")
        print("  - Filters change automatically in sequence (looping)")
        print("  - Form a rectangle with thumbs and index fingers to see filter")
        print("  - Move rectangle towards/away from camera to change filter")
        print("  - Move ring finger and pinky for manual change")
        print("  - Press 'q' to quit")
        print("  - Press 'n'/'p' for manual filter navigation")
        
        try:
            timestamp_ms = 0
            while True:
                ret, frame = self.camera.read_frame()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Apply default monochrome filter to entire frame
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
                
                # Process hands
                left_hand, right_hand = self.tracker.process_frame(frame, timestamp_ms)
                timestamp_ms += 33
                
                # Update finger tracking
                self.tracker.update_finger_tracking(left_hand, right_hand, frame.shape)
                
                # Auto change filter in sequence (looping)
                current_time = time.time()
                if current_time - self.last_auto_change_time > Config.AUTO_FILTER_CHANGE_INTERVAL:
                    self.current_filter = (self.current_filter + 1) % len(self.filters.filter_names)
                    self.last_auto_change_time = current_time
                    print(f"Auto filter: {self.filters.filter_names[self.current_filter]}")
                
                # Manual finger gesture detection
                if left_hand is not None or right_hand is not None:
                    movement_detected = None
                    
                    if left_hand is not None:
                        movement_detected = self.tracker.detect_finger_movement('left')
                    
                    if movement_detected is None and right_hand is not None:
                        movement_detected = self.tracker.detect_finger_movement('right')
                    
                    if movement_detected:
                        if current_time - self.last_gesture_time > Config.GESTURE_COOLDOWN:
                            if movement_detected == 'next':
                                self.current_filter = (self.current_filter + 1) % len(self.filters.filter_names)
                                print(f"Manual filter: {self.filters.filter_names[self.current_filter]}")
                            elif movement_detected == 'previous':
                                self.current_filter = (self.current_filter - 1) % len(self.filters.filter_names)
                                print(f"Manual filter: {self.filters.filter_names[self.current_filter]}")
                            
                            self.last_gesture_time = current_time
                            self.last_auto_change_time = current_time  # Reset auto timer
                            self.tracker.finger_history['left_ring'].clear()
                            self.tracker.finger_history['right_ring'].clear()
                            self.tracker.finger_history['left_pinky'].clear()
                            self.tracker.finger_history['right_pinky'].clear()
                
                # Update display region
                if left_hand is not None and right_hand is not None:
                    left_positions = self.tracker.get_finger_positions(left_hand, frame.shape)
                    right_positions = self.tracker.get_finger_positions(right_hand, frame.shape)
                    
                    if all(key in left_positions for key in ['thumb_tip', 'index_tip']) and \
                       all(key in right_positions for key in ['thumb_tip', 'index_tip']):
                        self.display_region.update_quad(
                            left_positions['thumb_tip'],
                            left_positions['index_tip'],
                            right_positions['thumb_tip'],
                            right_positions['index_tip']
                        )
                        
                        # Detect proximity gesture (moving quad towards/away from camera)
                        if current_time - self.last_proximity_time > Config.GESTURE_COOLDOWN:
                            proximity_action = self.display_region.detect_proximity_gesture()
                            if proximity_action:
                                if proximity_action == 'next':
                                    self.current_filter = (self.current_filter + 1) % len(self.filters.filter_names)
                                    print(f"Proximity filter: {self.filters.filter_names[self.current_filter]}")
                                elif proximity_action == 'previous':
                                    self.current_filter = (self.current_filter - 1) % len(self.filters.filter_names)
                                    print(f"Proximity filter: {self.filters.filter_names[self.current_filter]}")
                                
                                self.last_proximity_time = current_time
                                self.last_auto_change_time = current_time  # Reset auto timer
                else:
                    self.display_region.is_valid = False
                    self.display_region.target_alpha = 0.0
                    self.display_region.last_distance = None
                    self.display_region.distance_history.clear()
                
                # Apply filter in display region
                output_frame = self.display_region.apply_filter_in_region(
                    frame, self.filters, self.current_filter
                )
                
                # Draw quad outline
                self.display_region.draw_quad_outline(output_frame)
                
                # Draw hand landmarks
                self._draw_hand_landmarks(output_frame, left_hand, 'left')
                self._draw_hand_landmarks(output_frame, right_hand, 'right')
                
                # Draw finger connection lines in black
                self._draw_finger_connections(output_frame, left_hand, right_hand)
                
                # Display status
                status_text = f"Filter {self.current_filter + 1}/20: {self.filters.filter_names[self.current_filter]}"
                cv2.putText(output_frame, status_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display auto-change countdown
                time_to_next = Config.AUTO_FILTER_CHANGE_INTERVAL - (time.time() - self.last_auto_change_time)
                countdown_text = f"Next filter in: {max(0, int(time_to_next))}s"
                cv2.putText(output_frame, countdown_text, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display instructions
                cv2.putText(output_frame, "Form rectangle with thumbs & index fingers", 
                           (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(output_frame, "Filters auto-change in sequence", 
                           (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Highlight gesture fingers
                self._highlight_gesture_fingers(output_frame, left_hand, 'left')
                self._highlight_gesture_fingers(output_frame, right_hand, 'right')
                
                # Show frame
                cv2.imshow('Finger Frame Filter System', output_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('n'):
                    self.current_filter = (self.current_filter + 1) % len(self.filters.filter_names)
                    print(f"Manual filter: {self.filters.filter_names[self.current_filter]}")
                    self.last_auto_change_time = time.time()
                elif key == ord('p'):
                    self.current_filter = (self.current_filter - 1) % len(self.filters.filter_names)
                    print(f"Manual filter: {self.filters.filter_names[self.current_filter]}")
                    self.last_auto_change_time = time.time()
                    
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
            print("Finger Frame Filter System stopped")
    
    def _draw_hand_landmarks(self, frame: np.ndarray, 
                            landmarks: Optional[np.ndarray], hand_type: str):
        """Draw hand landmarks for visual feedback"""
        if landmarks is None:
            return
            
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17)
        ]
        
        color = (0, 0, 0)
        
        for connection in connections:
            start_idx, end_idx = connection
            start_point = (int(landmarks[start_idx][0] * frame.shape[1]), 
                          int(landmarks[start_idx][1] * frame.shape[0]))
            end_point = (int(landmarks[end_idx][0] * frame.shape[1]), 
                        int(landmarks[end_idx][1] * frame.shape[0]))
            cv2.line(frame, start_point, end_point, color, 2)
        
        for landmark in landmarks:
            point = (int(landmark[0] * frame.shape[1]), 
                    int(landmark[1] * frame.shape[0]))
            cv2.circle(frame, point, 3, color, -1)
    
    def _draw_finger_connections(self, frame: np.ndarray, 
                                 left_hand: Optional[np.ndarray],
                                 right_hand: Optional[np.ndarray]):
        """Draw connection lines between fingers of both hands in black"""
        if left_hand is None or right_hand is None:
            return
            
        left_positions = self.tracker.get_finger_positions(left_hand, frame.shape)
        right_positions = self.tracker.get_finger_positions(right_hand, frame.shape)
        
        required_keys = ['thumb_tip', 'index_tip']
        if not all(key in left_positions for key in required_keys) or \
           not all(key in right_positions for key in required_keys):
            return
        
        cv2.line(frame, left_positions['thumb_tip'], right_positions['thumb_tip'], 
                (0, 0, 0), 3)
        cv2.line(frame, left_positions['index_tip'], right_positions['index_tip'], 
                (0, 0, 0), 3)
        cv2.line(frame, left_positions['thumb_tip'], left_positions['index_tip'], 
                (0, 0, 0), 2)
        cv2.line(frame, right_positions['thumb_tip'], right_positions['index_tip'], 
                (0, 0, 0), 2)
        
        for point in [left_positions['thumb_tip'], left_positions['index_tip'],
                     right_positions['thumb_tip'], right_positions['index_tip']]:
            cv2.circle(frame, point, 6, (0, 0, 0), -1)
    
    def _highlight_gesture_fingers(self, frame: np.ndarray, 
                                  landmarks: Optional[np.ndarray], hand_type: str):
        """Highlight ring and pinky fingers for gesture detection"""
        if landmarks is None:
            return
            
        positions = self.tracker.get_finger_positions(landmarks, frame.shape)
        
        if 'ring_tip' in positions:
            cv2.circle(frame, positions['ring_tip'], 10, (255, 255, 255), 2)
            cv2.circle(frame, positions['ring_tip'], 8, (255, 255, 255), -1)
            cv2.putText(frame, "Ring", positions['ring_tip'], 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        if 'pinky_tip' in positions:
            cv2.circle(frame, positions['pinky_tip'], 10, (255, 255, 255), 2)
            cv2.circle(frame, positions['pinky_tip'], 8, (255, 255, 255), -1)
            cv2.putText(frame, "Pinky", positions['pinky_tip'], 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    app = MainApp()
    app.run()