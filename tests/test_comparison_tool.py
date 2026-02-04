import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.comparison_agent_tool import compare_movies

result = compare_movies.invoke(
    {"movie1": "Interstellar", "movie2": "Arrival"}
)

print(result)

