# The public headers of every layer. Added unconditionally so that a layer
# filling itself in edits only its own directory.
add_subdirectory(support)
add_subdirectory(trace)
add_subdirectory(engine)
add_subdirectory(model)
add_subdirectory(validate)
