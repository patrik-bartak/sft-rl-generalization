import re


fixed_prompt_key = "prompt"


def fix_mbxp_python_prompt(row):
    """
    Remove all doctest examples (>>> lines and their outputs) from the docstring
    of the function in the 'prompt' field. The actual function body remains unchanged.

    :param row: A dictionary with a 'prompt' key containing a function definition as a string.
    :type row: dict
    :return: A dictionary with the cleaned 'prompt' string.
    :rtype: dict
    """
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    inside_docstring = False
    docstring_delim = "\"\"\""
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # if stripped == "\"\"\"" or stripped == "```":
        #     cleaned_lines.append("    " + line.strip())
        #     i += 1
        #     continue

        if "https://" in stripped:
            cleaned_lines.append("    " + line.split(")")[-1])
            i += 1
            continue

        if "def" in stripped:
            cleaned_lines.append(line)
            i += 1
            continue

        # Detect docstring start
        if not inside_docstring:
            match = re.match(r'^\s*(?P<q>["\']{3})', stripped)
            if match:
                inside_docstring = True
            cleaned_lines.append("    " + line.strip())
            i += 1
            continue

        # Inside docstring
        if inside_docstring:
            # Detect docstring end
            if stripped.endswith(docstring_delim):
                inside_docstring = False
                cleaned_lines.append("    " + line.strip())
                i += 1
                continue

            # Skip doctest inputs and their output lines
            if stripped.startswith(">>>") or stripped.startswith("..."):
                # Skip input line
                i += 1
                # Skip following output lines (non-empty, non-`>>>`, non-docstring end)
                while i < n:
                    next_line = lines[i].strip()
                    if next_line.startswith(">>>") or next_line.startswith("...") or next_line == "":
                        break
                    if re.match(r'^\s*["\']{3}', next_line):  # docstring end
                        break
                    i += 1
                continue
        
        if ">>>" in stripped:
            i += 2
            continue

        # Keep line if not skipping
        cleaned_lines.append("    " + line.strip())
        i += 1
    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}

def fix_mbxp_perl_prompt(row):
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("# >>>"):
            # Skip input line
            i += 1
            # Skip output lines that follow (e.g., "# 8")
            while i < n:
                next_line = lines[i].strip()
                if next_line.startswith("# >>>") or next_line == "" or not next_line.startswith("#"):
                    break
                if re.match(r'#\s*\S+', next_line):
                    i += 1
                else:
                    break
            continue

        cleaned_lines.append(line)
        i += 1

    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}

def fix_mbxp_typescript_prompt(row):
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    inside_docblock = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Start of docblock
        if not inside_docblock:
            if stripped.startswith("/**"):
                inside_docblock = True
            cleaned_lines.append(line)
            i += 1
            continue

        if inside_docblock:
            # End of docblock
            if stripped.endswith("*/"):
                inside_docblock = False
                cleaned_lines.append(line)
                i += 1
                continue

            # Check if 'Examples:' is followed by doctests
            if stripped.lower().startswith("* examples:"):
                # Peek ahead to see if the next line(s) are >>> doctests
                j = i + 1
                while j < n and lines[j].strip().startswith("* >>>"):
                    j += 1
                if j > i + 1:
                    i = j  # skip 'Examples:' and following >>> lines
                    continue

            # Remove doctest-style example lines
            if re.match(r'^\*\s*>>>', stripped):
                i += 1
                continue

            cleaned_lines.append(line)
            i += 1

    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}

def fix_mbxp_php_prompt(row):
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    inside_docblock = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Detect start of docblock
        if not inside_docblock:
            if stripped.startswith("/**"):
                inside_docblock = True
            cleaned_lines.append(line)
            i += 1
            continue

        # Inside docblock
        if inside_docblock:
            if stripped.endswith("*/"):
                inside_docblock = False
                cleaned_lines.append(line)
                i += 1
                continue

            if "php >" in stripped:
                # Skip input line
                i += 1
                # Skip next line if it's likely output (not a comment, not empty, not another prompt)
                while i < n:
                    next_line = lines[i].strip()
                    if next_line.startswith("* php >") or next_line == "" or next_line.startswith("*/"):
                        break
                    if not next_line.startswith("*"):
                        break
                    # Line is a candidate for output (e.g. "* 8")
                    if re.match(r'^\*\s*\S+', next_line):
                        i += 1
                    else:
                        break
                continue

            cleaned_lines.append(line)
            i += 1

    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}

def fix_mbxp_swift_prompt(row):
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    inside_docblock = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Detect start of docblock
        if not inside_docblock:
            if stripped.startswith("/**"):
                inside_docblock = True
            cleaned_lines.append(line)
            i += 1
            continue

        # Inside docblock
        if inside_docblock:
            if stripped.endswith("*/"):
                inside_docblock = False
                cleaned_lines.append(line)
                i += 1
                continue

            if re.match(r'^\*\s*>>>', stripped):
                # Skip input line
                i += 1
                # Skip output lines that follow (e.g., "* 8")
                while i < n:
                    next_line = lines[i].strip()
                    if next_line.startswith("* >>>") or next_line == "" or next_line.startswith("*/"):
                        break
                    if not next_line.startswith("*"):
                        break
                    if re.match(r'^\*\s*\S+', next_line):
                        i += 1
                    else:
                        break
                continue

            cleaned_lines.append(line)
            i += 1

    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}

def fix_mbxp_cpp_prompt(row):
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    inside_docblock = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Start of docblock
        if not inside_docblock:
            if stripped.startswith("/**"):
                inside_docblock = True
            cleaned_lines.append(line)
            i += 1
            continue

        # Inside docblock
        if inside_docblock:
            if stripped.endswith("*/"):
                inside_docblock = False
                cleaned_lines.append(line)
                i += 1
                continue

            # Skip input line
            if re.match(r'^\*\s*>\s*.*\(', stripped):
                i += 1
                # Skip output line (e.g., "* 8")
                while i < n:
                    next_line = lines[i].strip()
                    if next_line.startswith("* >") or next_line == "" or next_line.startswith("*/"):
                        break
                    if not next_line.startswith("*"):
                        break
                    if re.match(r'^\*\s*\S+', next_line):
                        i += 1
                    else:
                        break
                continue

            cleaned_lines.append(line)
            i += 1

    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}

def fix_mbxp_java_prompt(row):
    lines = row["prompt"].splitlines()
    cleaned_lines = []
    inside_docblock = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Detect start of docblock
        if not inside_docblock:
            if stripped.startswith("/**"):
                inside_docblock = True
            cleaned_lines.append(line)
            i += 1
            continue

        # Inside docblock
        if inside_docblock:
            if stripped.endswith("*/"):
                inside_docblock = False
                cleaned_lines.append(line)
                i += 1
                continue

            if re.match(r'^\*\s*>', stripped):
                # Skip input line
                i += 1
                # Skip next line if it's likely output
                while i < n:
                    next_line = lines[i].strip()
                    if next_line.startswith("* >") or next_line == "" or next_line.startswith("*/"):
                        break
                    if not next_line.startswith("*"):
                        break
                    if re.match(r'^\*\s*\S+', next_line):  # likely an output line
                        i += 1
                    else:
                        break
                continue

            cleaned_lines.append(line)
            i += 1

    fixed_prompt = "\n".join(cleaned_lines)
    return {fixed_prompt_key: fixed_prompt}
