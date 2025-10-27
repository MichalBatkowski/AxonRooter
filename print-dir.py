import os


def print_directory_structure(root_path, indent=""):
    for item in os.listdir(root_path):
        item_path = os.path.join(root_path, item)
        if os.path.isdir(item_path):
            print(f"{indent}📁 {item}/")
            print_directory_structure(item_path, indent + "    ")
        else:
            print(f"{indent}📄 {item}")


# Example usage:
root_dir = "./"
print_directory_structure(root_dir)
