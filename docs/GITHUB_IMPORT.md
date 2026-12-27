# GitHub import

Suggested repository: LucioVagner/gnn-node-classification-benchmark. The researcher will create the repository. This version has not been uploaded, and no unrelated repository was changed.

Extract the GitHub-ready ZIP into a new directory. Keep the repository private until the actual contributors have approved author attribution, code/data rights and sharing. The ZIP omits the original confidential submission and notebook, raw datasets, virtual environment, previous invalidated runs and transient build files. It includes the new source, generated run artifacts and manuscript.

Authenticate GitHub with your own account if needed, then from the extracted repository top-level directory:

    gh auth login
    git init -b main
    git add .
    git commit -m "Add reproducible label-scarce graph classification study"
    git remote add origin https://github.com/LucioVagner/gnn-node-classification-benchmark.git
    git push -u origin main

Create the empty repository first (private recommended). If it already contains commits, do not force-push over them; inspect and merge carefully or import into a fresh branch. Review GitHub Actions results. No remote workflow has yet been executed.

Do not add a public GitHub URL or DOI to the manuscript until they actually exist. Research-data rights and the choice of code license need contributor verification before public release.
