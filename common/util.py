def oneline(text: str, n: int = 50) -> str:
    """개행·연속공백을 공백 하나로 정규화한 뒤 n자까지 잘라 반환합니다."""
    flat = " ".join(text.split())
    return flat[:n] + "..." if len(flat) > n else flat