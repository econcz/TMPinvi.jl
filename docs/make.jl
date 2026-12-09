using Documenter
using TMPinvi

makedocs(;
    sitename = "TMPinvi.jl",
    authors = "Ilya Bolotov",
    modules = [TMPinvi],
    repo = Remotes.GitHub("econcz", "TMPinvi.jl"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://econcz.github.io/TMPinvi.jl",
        edit_link = "main",
        size_threshold = 400 * 2^10,
    ),
    pages = [
        "Home" => "index.md",
        "How TMPinvi Works" => "method.md",
        "Examples" => "examples.md",
        "User Reference" => "reference.md",
        "Troubleshooting and Limitations" => "troubleshooting.md",
        "Differences and Changes" => "versions.md",
        "Citing and License" => "citing.md",
        "API" => "api.md",
    ],
    checkdocs = :exports,
)

deploydocs(;
    repo = "github.com/econcz/TMPinvi.jl",
    devbranch = "main",
)
