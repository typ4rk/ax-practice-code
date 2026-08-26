from pathlib import Path
from typing import Any


def oneline(text: str, n: int = 50) -> str:
    """개행·연속공백을 공백 하나로 정규화한 뒤 n자까지 잘라 반환합니다."""
    flat = " ".join(text.split())
    return flat[:n] + "..." if len(flat) > n else flat


def path_with_name(file_path: str | Path, name: str) -> Path:
    """주어진 파일과 같은 폴더에 있는 새 파일 경로를 반환합니다."""
    return Path(file_path).resolve().with_name(name)


def save_graph_png(graph: Any, root_path: str | Path, output_name: str) -> None:
    """LangGraph를 PNG로 저장하고 실패하면 Mermaid 텍스트를 출력합니다."""
    try:
        output_path = path_with_name(root_path, output_name)
        graph.get_graph().draw_mermaid_png(output_file_path=str(output_path))
        print(f"{output_name} 저장 완료")
    except Exception as error:
        print("PNG 저장은 건너뜁니다:", error)
        print(graph.get_graph().draw_mermaid())