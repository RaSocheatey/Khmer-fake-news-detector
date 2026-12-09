# Example images (synthetic shapes, not real news photos)

| File | Expected result |
|---|---|
| `reposted_copy_of_known_image.jpg` | Resized and re-compressed copy of `data/known_fake_images/demo_known_image.jpg`, so it should be flagged as a **match** |
| `edited_photo_with_pasted_area.jpg` | Has a pasted block. Its outline shows in the **ELA** heatmap |
| `unedited_photo.jpg` | The same scene without the paste, for comparison |

Try: `kfn check-image examples/edited_photo_with_pasted_area.jpg`
