"""Middleware for rate limiting and input validation."""

from typing import Optional, Tuple
import io


class RateLimiter:
    """Simple rate limiter (requests per minute per IP)."""
    
    def __init__(self, requests_per_minute: int = 100):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_minute: Max requests allowed per minute per IP
        """
        self.requests_per_minute = requests_per_minute
        self.request_history = {}  # IP -> list of timestamps
    
    def is_allowed(self, client_ip: str) -> bool:
        """
        Check if client IP is allowed to make a request.
        
        Args:
            client_ip: Client IP address
        
        Returns:
            True if allowed, False if rate limited
        
        TODO: Implement rate limiting
        - Track request timestamps per IP
        - Count requests in last minute
        - Return True if under limit, False if exceeded
        """
        import time
        current_time = time.time()
        
        if client_ip not in self.request_history:
            self.request_history[client_ip] = []
        
        # Remove timestamps older than 1 minute
        cutoff_time = current_time - 60
        self.request_history[client_ip] = [
            t for t in self.request_history[client_ip] if t > cutoff_time
        ]
        
        # Check if under limit
        if len(self.request_history[client_ip]) < self.requests_per_minute:
            self.request_history[client_ip].append(current_time)
            return True
        return False
    
    def allow_request(self, client_ip: str) -> bool:
        """Alias for is_allowed for API compatibility."""
        return self.is_allowed(client_ip)


class AudioValidator:
    """Validate audio file inputs."""
    
    def __init__(
        self,
        max_duration: float = 30.0,
        min_duration: float = 0.5,
        allowed_formats: Tuple[str, ...] = ("wav", "mp3", "m4a", "flac"),
        max_file_size_mb: float = 50.0,
    ):
        """
        Initialize audio validator.
        
        Args:
            max_duration: Maximum audio duration in seconds
            min_duration: Minimum audio duration in seconds
            allowed_formats: Allowed audio file formats
            max_file_size_mb: Maximum file size in MB
        """
        self.max_duration = max_duration
        self.min_duration = min_duration
        self.allowed_formats = allowed_formats
        self.max_file_size_bytes = int(max_file_size_mb * 1024 * 1024)
    
    def validate_file(
        self,
        audio_data: bytes,
        filename: str,
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate audio file.
        
        Args:
            audio_data: Audio file bytes
            filename: Original filename
        
        Returns:
            Tuple of (is_valid, error_message)
        
        TODO: Implement validation
        - Check file size
        - Check file format (extension)
        - Try to load and check duration
        - Return (True, None) if valid, else (False, error_message)
        """
        # Check file size
        is_valid, error = self.check_file_size(audio_data)
        if not is_valid:
            return False, error
        
        # Check format
        is_valid, error = self.check_format(filename)
        if not is_valid:
            return False, error
        
        # Check duration
        is_valid, error = self.check_duration(audio_data)
        if not is_valid:
            return False, error
        
        return True, None
    
    def check_file_size(self, audio_data: bytes) -> Tuple[bool, Optional[str]]:
        """Check if file size is acceptable."""
        size = len(audio_data)
        if size > self.max_file_size_bytes:
            return False, f"File too large ({size / 1024 / 1024:.1f} MB, max {self.max_file_size_bytes / 1024 / 1024:.1f} MB)"
        return True, None
    
    def check_format(self, filename: str) -> Tuple[bool, Optional[str]]:
        """Check if file format is allowed."""
        ext = filename.split(".")[-1].lower()
        if ext not in self.allowed_formats:
            return False, f"Format {ext} not supported. Allowed: {', '.join(self.allowed_formats)}"
        return True, None
    
    def check_duration(
        self,
        audio_data: bytes,
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if audio duration is acceptable.
        
        Args:
            audio_data: Audio file bytes
        
        Returns:
            Tuple of (is_valid, error_message)
        
        TODO: Implement duration check
        - Load audio
        - Get duration
        - Check against min/max
        """
        try:
            import librosa
            audio, sr = librosa.load(io.BytesIO(audio_data), sr=16000, mono=True)
            duration = len(audio) / sr
            
            if duration < self.min_duration:
                return False, f"Audio too short ({duration:.1f}s, min {self.min_duration}s)"
            if duration > self.max_duration:
                return False, f"Audio too long ({duration:.1f}s, max {self.max_duration}s)"
            
            return True, None
        except Exception as e:
            return False, f"Could not load audio: {str(e)}"
    
    def validate(self, audio_data: bytes, filename: str) -> bool:
        """Validate audio and return boolean (for API compatibility)."""
        is_valid, _ = self.validate_file(audio_data, filename)
        return is_valid
