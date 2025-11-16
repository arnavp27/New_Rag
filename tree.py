import os

def print_directory_tree(path='.', prefix='', is_last=True):
    """
    Recursively prints a tree structure of the directory starting from the given path.
    
    Args:
    path (str): The root directory path to start from. Defaults to current directory '.'.
    prefix (str): The prefix string for indentation and connectors.
    is_last (bool): Whether this is the last item in the parent list (for drawing connectors).
    """
    # Get the basename of the current path for display
    basename = os.path.basename(path) if path != '.' else os.path.basename(os.getcwd())
    
    # If it's the root, print it without prefix
    if prefix == '':
        print(basename + '/')
        contents = [item for item in sorted(os.listdir(path)) if not item.startswith('.')]  # Skip hidden files
        for i, item in enumerate(contents):
            item_path = os.path.join(path, item)
            new_is_last = i == len(contents) - 1
            new_prefix = '│   ' if not new_is_last else '    '
            print_directory_tree(item_path, new_prefix, new_is_last)
        return
    
    # Print the current item
    connector = '└── ' if is_last else '├── '
    print(prefix[:-4] + connector + basename + ('/' if os.path.isdir(path) else ''))
    
    # If it's a directory, recurse into its contents
    if os.path.isdir(path):
        contents = [item for item in sorted(os.listdir(path)) if not item.startswith('.')]  # Skip hidden files
        for i, item in enumerate(contents):
            item_path = os.path.join(path, item)
            new_is_last = i == len(contents) - 1
            new_prefix = prefix + ('    ' if is_last else '│   ')
            print_directory_tree(item_path, new_prefix, new_is_last)

# Run the function for the current directory
if __name__ == '__main__':
    print_directory_tree()