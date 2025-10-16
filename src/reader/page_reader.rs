use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::column::page::{self, Page};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::thread;
use crossbeam_channel::bounded;
use anyhow::Result;


/// Configuration for parallel page reading
pub struct ParallelReadConfig {
    /// NUmber of parallel IO threads to use
    pub io_num_threads: usize,
    /// Capacity of the channel between IO and CPU threads
    pub channel_capacity: usize,
    /// Number of parallel tasks to use
    pub num_parallelism: usize,
    /// Number of rows to process in each batch
    pub batch_size: usize,
}

impl Default for ParallelReadConfig {
    fn default() -> Self {
        Self {
            io_num_threads: 4,
            channel_capacity: 8,
            num_parallelism: num_cpus::get(),
            batch_size: 1024,
        }
    }
}

pub fn benchmark_io_cpu_pipeline<P:AsRef<Path>>(file_path:P,config: ParallelReadConfig) -> Result<()>{
    let file = File::open(file_path)?;
    let serialised_reader = SerializedFileReader::new(file)?;
    let metadata = serialised_reader.metadata();
    let num_row_groups = metadata.num_row_groups();
    let columns = metadata.file_metadata().schema_descr().num_columns();
    println!("File has {} row groups and {} columns",num_row_groups,columns);

    let (io_sender,cpu_receiver) = bounded::<Page>(config.channel_capacity);

    let mut work_units = Vec::new();
    for rg in 0..num_row_groups{
        for col in 0..columns{
            work_units.push((rg,col));
        }   
    }
    
    let work_units = Arc::new(work_units);
    let work_counter = Arc::new(AtomicUsize::new(0));
    let serialised_reader = Arc::new(serialised_reader);
    let mut io_handles = Vec::new();

    for thread_id in 0..config.io_num_threads{
        let work_unit = Arc::clone(&work_units);
        let work_counter = Arc::clone(&work_counter);
        let io_sender = io_sender.clone();
        let reader = serialised_reader.clone();

        let handle = thread::spawn( move || {
            loop {
                let index = work_counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if index >= work_unit.len() {
                    break; // No more work units
                }
                let (rg, col) = work_unit[index];
                let row_group = reader.get_row_group(rg).unwrap();
                let mut page_reader = row_group.get_column_page_reader(col).unwrap();

                loop {
                    match page_reader.get_next_page() {
                        Ok(Some(page)) => {
                            if let Err(e) = io_sender.send(page) {
                                eprintln!("Error sending page to CPU thread: {}", e);
                                break;
                            }
                        }
                        Ok(None) => {
                            // End of the column chunk
                            println!("Finished reading pages for row group {}, column {}", rg, col);
                            break;
                        }
                        Err(e) => {
                            eprintln!("Error reading page: {}", e);
                            break;
                        }
                    }
                }
            }
        });
        io_handles.push(handle);
    }

    drop(io_sender); // Close the sender to signal no more pages will be sent

    //process pages in CPU threads
    let mut cpu_handles = Vec::new();
    for _ in 0..config.num_parallelism{
        let cpu_receiver = cpu_receiver.clone();
        let handle = thread::spawn( move || {
            while let Ok(page) = cpu_receiver.recv(){
                if let Err(err) = decode(page) {
                    eprintln!("Error decoding page: {}",err);
                }
            }
        });
        cpu_handles.push(handle);
    }

    drop(cpu_receiver); // Close the receiver to signal no more pages will be received

    for handle in io_handles{
        handle.join().unwrap();
    }

    for handle in cpu_handles{
        handle.join().unwrap();
    }

    Ok(())
}

/// Reads a parquet file and processes its pages in parallel
pub fn read_pages_parallel<P: AsRef<Path>>(
    file_path: P,
    config: ParallelReadConfig,
) -> Result<()> {
    // Set up thread pool with the specified parallelism
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.num_parallelism)
        .build()?;

    // Open the parquet file
    let file = File::open(file_path)?;
    let reader = SerializedFileReader::new(file)?;
    
    // Get file metadata
    let file_metadata = reader.metadata();
    let columns = file_metadata.file_metadata().schema_descr().num_columns();
    let num_row_groups = file_metadata.num_row_groups();

    for i in 0..num_row_groups{
        let row_group = reader.get_row_group(i).unwrap();
        for col in 0..columns{
            let mut page_reader = row_group.get_column_page_reader(col).unwrap();
            
            match page_reader.get_next_page() {
                Ok(Some(page)) => {
                    if let Err(e) = decode(page) {
                        eprintln!("Error decoding page: {}", e);
                    }
                }
                Ok(None) => {
                    // End of the column chunk
                    println!("Finished reading pages for column {}", col);
                    break;
                }
                Err(e) => {
                    eprintln!("Error reading page: {}", e);
                    break;
                }
            }
        }
    }
    
    log::info!(
        "Processing {} row groups with {} threads",
        num_row_groups,
        config.num_parallelism
    );

    Ok(())
}

/// simulates decoding a parquet page and extracting the data
fn decode(page: Page) -> Result<()> {
    match page {
        Page::DataPage {buf,num_values, ..} => decode_page_data(buf, num_values),
        Page::DataPageV2 { buf, num_values, .. } => decode_page_data(buf, num_values),
        Page::DictionaryPage { buf, num_values, .. } => decode_page_data(buf, num_values),
    }
    Ok(())
}

fn decode_page_data(buf: bytes::Bytes, num_values: u32) {
    println!(
        "Data page: {} values, buffer size: {} bytes",
        num_values, buf.len()
    );
    let work = buf.len() /1000;
    for unit in 0..work{
       //simulate decoding work
       let _dummy:f64 = (0..1000).map(|i| i as f64 * 0.5).sum(); 
    }
}

// /// Decodes page data based on the encoding type
// fn decode_page_data(buf: &[u8], num_values: u32, encoding: parquet::basic::Encoding) -> Result<()> {
//     use parquet::basic::Encoding;
    
//     println!("Decoding {} values with encoding {:?}", num_values, encoding);
//     println!("Data buffer size: {} bytes", buf.len());
    
//     match encoding {
//         Encoding::PLAIN => {
//             println!("Plain encoding - data is stored as-is");
//             // For plain encoding, data is stored directly
//             // The actual decoding would depend on the physical type
//         }
//         Encoding::RLE_DICTIONARY => {
//             println!("RLE Dictionary encoding - values are indices into a dictionary");
//             // Dictionary encoded values are typically stored as integers
//         }
//         Encoding::RLE => {
//             println!("Run Length Encoding");
//             // RLE encodes repeated values efficiently
//         }
//         Encoding::DELTA_BINARY_PACKED => {
//             println!("Delta binary packed encoding");
//             // Efficient for sorted integer sequences
//         }
//         Encoding::DELTA_LENGTH_BYTE_ARRAY => {
//             println!("Delta length byte array encoding");
//             // Efficient for byte arrays with similar lengths
//         }
//         Encoding::DELTA_BYTE_ARRAY => {
//             println!("Delta byte array encoding");
//             // Efficient for byte arrays with common prefixes
//         }
//         _ => {
//             println!("Other encoding type: {:?}", encoding);
//         }
//     }
    
//     Ok(())
// }

/// Decodes dictionary page data
fn decode_dictionary_data(buf: &[u8], num_values: u32, encoding: parquet::basic::Encoding) -> Result<()> {
    println!("Decoding dictionary with {} values", num_values);
    println!("Dictionary buffer size: {} bytes", buf.len());
    println!("Dictionary encoding: {:?}", encoding);
    
    // Dictionary pages typically use PLAIN encoding
    // The actual values would be decoded based on the physical type
    
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use anyhow::{Result,Error, Ok};
    use tempfile::tempdir;
    use parquet::file::properties::{WriterProperties,WriterVersion};
    use parquet::schema::parser::parse_message_type;
    use parquet::file::writer::SerializedFileWriter;


    fn create_large_test_parquet(path:&Path,num_rows:usize,num_row_groups:usize) -> Result<()>{
        let schema = "message schema {
        REQUIRED INT32 id;
        OPTIONAL BINARY name (UTF8);
        OPTIONAL DOUBLE value;
        OPTIONAL INT64 timestamp;
        }";

        let schema = Arc::new(parse_message_type(schema)?);
        let file = File::create(path)?;
        let props = Arc::new(WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_max_row_group_size(num_rows/num_row_groups) 
        .build());

        let mut writer = SerializedFileWriter::new(file, schema, props)?;

        let rows_per_group = num_rows / num_row_groups;
        for group in 0..num_row_groups{
            let mut row_group_writer = writer.next_row_group()?;
            let start_id = group*rows_per_group;
            let end_id = start_id + rows_per_group;

            // Write data for each column here
            {
                let mut id_writer = row_group_writer.next_column().unwrap().expect("could not get column writer");
                let typed_id_writer = id_writer.typed::<parquet::data_type::Int32Type>();
                let ids: Vec<i32> = (start_id..end_id).map(|i| i as i32).collect();
                typed_id_writer.write_batch(&ids, None, None)?;
            }

            {
                let mut name_writer = row_group_writer.next_column().unwrap().expect("could not get column writer");
                let typed_name_writer = name_writer.typed::<parquet::data_type::ByteArrayType>();
                let names: Vec<parquet::data_type::ByteArray> = (start_id..end_id).map(|i| format!("name_{}",i).as_bytes().into()).collect();
                typed_name_writer.write_batch(&names,None,None)?;
            }

            {
                let mut value_writer = row_group_writer.next_column().unwrap().expect("could not get column writer");
                let typed_value_writer = value_writer.typed::<parquet::data_type::DoubleType>();
                let values: Vec<f64> = (start_id..end_id).map(|i| i as f64 * 2.5).collect();
                typed_value_writer.write_batch(&values, None, None)?;
            }

             {
                let mut ts_writer = row_group_writer.next_column().unwrap().expect("timestamp column");
                let typed_writer = ts_writer.typed::<parquet::data_type::Int64Type>();
                let timestamps: Vec<i64> = (start_id..end_id).map(|i| i as i64 * 1000).collect();
                typed_writer.write_batch(&timestamps, None, None)?;
            }

            row_group_writer.close()?;
        }

        writer.close()?;

        Ok(())
    }

    fn create_test_parquet(path: &Path) -> Result<()> {
        let schema = "message schema {
            REQUIRED INT32 id;
            OPTIONAL BINARY name (UTF8);
            OPTIONAL DOUBLE value;
        }";

        let schema = Arc::new(parse_message_type(schema)?);
        let file = File::create(path)?;
        let props = Arc::new(WriterProperties::builder().build());
        let mut writer = SerializedFileWriter::new(file, schema, props)?;
        
        let mut row_group_writer = writer.next_row_group()?;
        
        // Write ID column
        {
        let mut id_writer = row_group_writer.next_column().unwrap().expect("msg");
       let typed_id_writer = id_writer.typed::<parquet::data_type::Int32Type>();
        typed_id_writer.write_batch(&[1, 2, 3], None, None)?;
        //typed_id_writer.close()?;
       }
        
        // Write Name column
        {
        let mut name_writer = row_group_writer.next_column().unwrap().expect("msg");
        let typed_name_writer = name_writer.typed::<parquet::data_type::ByteArrayType>();
        
        let names = ["Alice", "Bob", "Charlie"]
            .iter()
            .map(|s| s.as_bytes().into())
            .collect::<Vec<parquet::data_type::ByteArray>>();
            
        typed_name_writer.write_batch(
            &names,
            None,  // def_levels
            None,  // rep_levels
        )?;
        //typed_name_writer.close()?;
    }
        
        row_group_writer.close()?;
        writer.close()?;
        
        Ok(())
    }


    fn benchmark_page_level_read(config:ParallelReadConfig, file_path:&Path) -> Result<std::time::Duration,Error> {
        let start = Instant::now();
        benchmark_io_cpu_pipeline(file_path, config);
        Ok(start.elapsed())
    }

    #[test]
    fn test_read_pages_parallel() -> Result<()> {
        let dir = tempdir()?;
        let file_path = dir.path().join("test.parquet");
        
        // Create a test parquet file
        create_test_parquet(&file_path)?;
        
        // Test with 2 threads
        let config = ParallelReadConfig {
            num_parallelism: 2,
            batch_size: 1024,
            io_num_threads: todo!(),
            channel_capacity: todo!(),
        };
        
        let result = read_pages_parallel(&file_path, config);
        assert!(result.is_ok());
        
        dir.close()?;
        Ok(())
    }
        #[test]
       fn test_scalability_benchmark() -> Result<()> {
        let dir = tempdir()?;
        
        println!("\nScalability test with different file sizes:");

        let config = ParallelReadConfig::default();
        
        for (rows, row_groups) in [(1000, 2), (5000, 5), (10000, 10)] {
            let file_path = dir.path().join(format!("scale_{}_{}.parquet", rows, row_groups));
            create_large_test_parquet(&file_path, rows, row_groups)?;
            
            let pipeline_time = benchmark_page_level_read(config,&file_path.to_path_buf());
            let rowgroup_time: Result<Duration,Error> = todo!();//read_rowgroup_level(&file_path)?;
            let column_time: Result<Duration,Error> = todo!(); //read_column_parallel(&file_path)?;
            
            println!("Rows: {}, RowGroups: {}", rows, row_groups);
            println!("  Row-group: {:?}", rowgroup_time);
            println!("  Pipelined: {:?} (speedup: {:.2}x)", 
                pipeline_time, 
                rowgroup_time.unwrap().as_nanos() as f64 / pipeline_time.unwrap().as_nanos() as f64
            );
            println!("  Column-wise: {:?} (speedup: {:.2}x)", 
                column_time,
                rowgroup_time.unwrap().as_nanos() as f64 / column_time.unwrap().as_nanos() as f64
            );
        }
        
        dir.close()?;
        Ok(())
    }
}