def parse_cvrplib(file_path):
    data = {
        "name": None,
        "type": None,
        "dimension": None,
        "capacity": None,
        "edge_weight_type": None,
        "coordinates": {},
        "demands": {},
        "depot": None
    }

    section = None

    with open(file_path, "r") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            if line.startswith("NAME"):
                data["name"] = line.split(":", 1)[1].strip()

            elif line.startswith("TYPE"):
                data["type"] = line.split(":", 1)[1].strip()

            elif line.startswith("DIMENSION"):
                data["dimension"] = int(
                    line.split(":", 1)[1].strip()
                )

            elif line.startswith("CAPACITY"):
                data["capacity"] = int(
                    line.split(":", 1)[1].strip()
                )

            elif line.startswith("EDGE_WEIGHT_TYPE"):
                data["edge_weight_type"] = (
                    line.split(":", 1)[1].strip()
                )

            elif line == "NODE_COORD_SECTION":
                section = "coordinates"

            elif line == "DEMAND_SECTION":
                section = "demands"

            elif line == "DEPOT_SECTION":
                section = "depot"

            elif line == "EOF":
                break

            elif section == "coordinates":
                parts = line.split()
                node_id = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                data["coordinates"][node_id] = (x, y)

            elif section == "demands":
                parts = line.split()
                node_id = int(parts[0])
                demand = int(parts[1])
                data["demands"][node_id] = demand

            elif section == "depot":
                depot_id = int(line)

                if depot_id != -1:
                    data["depot"] = depot_id

    return data