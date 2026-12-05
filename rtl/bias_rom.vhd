-- ============================================================
-- bias_rom.vhd
-- ============================================================
-- INT32 Bias ROM for FPGA QNN Accelerator
--
-- Features:
--   - Synchronous BRAM-style read
--   - One-cycle latency
--   - Loads signed decimal INT32 values from .mem file
--   - FPGA synthesis friendly
--   - Quartus / Vivado compatible
--
-- Example bias file:
--
--   1245
--   -998
--   45231
--   ...
--
-- ============================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity bias_rom is

    generic(

        --------------------------------------------------------
        -- Path to bias memory file
        --------------------------------------------------------
        MEM_FILE : string := "";

        --------------------------------------------------------
        -- Number of bias values
        --------------------------------------------------------
        DEPTH : natural := 128;

        --------------------------------------------------------
        -- Address width
        -- Example:
        --   128 entries -> 7 bits
        --------------------------------------------------------
        ADDR_WIDTH : natural := 7
    );

    port(

        --------------------------------------------------------
        -- Clock
        --------------------------------------------------------
        clk : in std_logic;

        --------------------------------------------------------
        -- Read enable
        --------------------------------------------------------
        en : in std_logic;

        --------------------------------------------------------
        -- Bias address
        --------------------------------------------------------
        addr : in std_logic_vector(
                    ADDR_WIDTH-1 downto 0
               );

        --------------------------------------------------------
        -- INT32 bias output
        --------------------------------------------------------
        data_out : out signed(31 downto 0)
    );

end entity;

architecture rtl of bias_rom is

    ------------------------------------------------------------
    -- Memory array type
    ------------------------------------------------------------
    type mem_array_t is array(
        0 to DEPTH-1
    ) of signed(31 downto 0);

    ------------------------------------------------------------
    -- File initialization function
    ------------------------------------------------------------
    impure function init_from_file(
        filename : string
    ) return mem_array_t is

        --------------------------------------------------------
        -- File object
        --------------------------------------------------------
        file mem_file : text;

        --------------------------------------------------------
        -- Variables
        --------------------------------------------------------
        variable line_buffer : line;

        variable mem : mem_array_t :=
            (others => (others => '0'));

        variable value : integer;

        variable idx : integer := 0;

        variable status : file_open_status;

    begin

        --------------------------------------------------------
        -- Open memory file
        --------------------------------------------------------
        if filename /= "" then

            file_open(
                status,
                mem_file,
                filename,
                read_mode
            );

            ----------------------------------------------------
            -- Read all values
            ----------------------------------------------------
            if status = open_ok then

                while not endfile(mem_file)
                and idx < DEPTH loop

                    readline(
                        mem_file,
                        line_buffer
                    );

                    ------------------------------------------------
                    -- Read decimal integer
                    ------------------------------------------------
                    read(
                        line_buffer,
                        value
                    );

                    ------------------------------------------------
                    -- Store as signed(31 downto 0)
                    ------------------------------------------------
                    mem(idx) :=
                        to_signed(
                            value,
                            32
                        );

                    idx := idx + 1;

                end loop;

                file_close(mem_file);

                assert idx = DEPTH
                    report "Bias ROM file has fewer entries than DEPTH: " & filename
                    severity failure;

            else

                assert false
                    report "Cannot open bias ROM file: " & filename
                    severity failure;

            end if;

        else

            assert false
                report "Bias ROM MEM_FILE generic is empty"
                severity failure;

        end if;

        return mem;

    end function;

    ------------------------------------------------------------
    -- ROM storage
    ------------------------------------------------------------
    signal rom_data : mem_array_t :=
        init_from_file(MEM_FILE);

    ------------------------------------------------------------
    -- Registered output
    ------------------------------------------------------------
    signal data_reg :
        signed(31 downto 0);

begin

    ------------------------------------------------------------
    -- Synchronous ROM read
    -- One-cycle latency
    ------------------------------------------------------------
    process(clk)
    begin

        if rising_edge(clk) then

            if en = '1' then

                data_reg <=
                    rom_data(
                        to_integer(
                            unsigned(addr)
                        )
                    );

            end if;

        end if;

    end process;

    ------------------------------------------------------------
    -- Output
    ------------------------------------------------------------
    data_out <= data_reg;

end architecture rtl;
