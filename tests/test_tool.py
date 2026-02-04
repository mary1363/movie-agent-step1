from agents.movie_agent_tool import recommend_movies

result = recommend_movies.invoke(
    "Recommend high rated sci-fi movies"
)

print(result)
