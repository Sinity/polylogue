fn main() -> serde_json::Result<()> {
    println!("{}", polylogue::operation_table()?);
    Ok(())
}
