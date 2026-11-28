from cvrplib_parser import parse_cvrplib

file_path = "data/A-n32-k5.vrp"

data = parse_cvrplib(file_path)

print("===== CVRPLIB INSTANCE =====")
print("Name:", data["name"])
print("Type:", data["type"])
print("Dimension:", data["dimension"])
print("Capacity:", data["capacity"])
print("Edge Weight Type:", data["edge_weight_type"])
print("Depot:", data["depot"])

print("\nNumber of coordinates:", len(data["coordinates"]))
print("Number of demands:", len(data["demands"]))

print("\nFirst 5 coordinates:")
for node_id, coordinate in list(data["coordinates"].items())[:5]:
    print(node_id, coordinate)

print("\nFirst 5 demands:")
for node_id, demand in list(data["demands"].items())[:5]:
    print(node_id, demand)
    