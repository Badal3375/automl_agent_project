from django.shortcuts import render
from .forms import UploadFileForm
import os
from .ml_agent import run_automl

def index(request):
    results = None
    best_model = None

    if request.method == "POST":
        form = UploadFileForm(request.POST, request.FILES)

        if form.is_valid():
            file = request.FILES['file']
            file_path = os.path.join("media", file.name)

            os.makedirs("media", exist_ok=True)

            with open(file_path, 'wb+') as destination:
                for chunk in file.chunks():
                    destination.write(chunk)

            results, best_model = run_automl(file_path)

    else:
        form = UploadFileForm()

    return render(request, "index.html", {
        "form": form,
        "results": results,
        "best_model": best_model
    })
