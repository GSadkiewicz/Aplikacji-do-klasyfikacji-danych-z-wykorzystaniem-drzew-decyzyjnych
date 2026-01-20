from django.urls import path
from .views import upload_and_show_tree

urlpatterns = [
    path('', upload_and_show_tree, name='upload_and_show_tree'),
]
