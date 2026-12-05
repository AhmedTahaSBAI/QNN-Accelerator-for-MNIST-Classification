library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

use work.types_pkg.all;

entity qnn_core_batch_tb is
end entity;

architecture sim of qnn_core_batch_tb is

    constant CLK_PERIOD : time := 10 ns;
    constant TIMEOUT_CYCLES : natural := 50000;
    constant N_IMAGES : natural := 2000;        -- doit correspondre à N_TEST côté Python
    constant IMG_SIZE : natural := 784;

    signal clk : std_logic := '0';
    signal rst : std_logic := '1';
    signal start : std_logic := '0';
    signal image_mem : pixel_vec_t := (others => (others => '0'));
    signal image_addr : std_logic_vector(9 downto 0) := (others => '0');
    signal image_pixel : std_logic_vector(7 downto 0) := (others => '0');
    signal prediction : std_logic_vector(3 downto 0);
    signal done : std_logic;

    -- Compteurs de résultats
    signal correct_count : natural := 0;
    signal total_count   : natural := 0;

begin

    drive_image_pixel : process(clk, rst)
    begin
        if rst = '1' then
            image_pixel <= (others => '0');
        elsif rising_edge(clk) then
            if to_integer(unsigned(image_addr)) < image_mem'length then
                image_pixel <= std_logic_vector(
                    image_mem(to_integer(unsigned(image_addr)))
                );
            else
                image_pixel <= (others => '0');
            end if;
        end if;
    end process;

    dut : entity work.qnn_core
        port map(
            clk         => clk,
            rst         => rst,
            start       => start,
            image_addr  => image_addr,
            image_pixel => image_pixel,
            prediction  => prediction,
            done        => done
        );

    clk <= not clk after CLK_PERIOD / 2;

    stimulus : process
        file image_file : text open read_mode is "test_images.mem";
        file label_file : text open read_mode is "test_labels.mem";
        variable line_buffer : line;
        variable pixel_value : integer;
        variable label_value : integer;
        variable predicted   : integer;
    begin

        -- Reset initial
        rst <= '1';
        wait for 5 * CLK_PERIOD;
        wait until rising_edge(clk);
        rst <= '0';
        wait until rising_edge(clk);

        -- Boucle sur toutes les images
        for img_idx in 0 to N_IMAGES - 1 loop

            -- Charger l'image courante depuis le fichier
            for i in 0 to IMG_SIZE - 1 loop
                assert not endfile(image_file)
                    report "test_images.mem has fewer pixels than expected"
                    severity failure;
                readline(image_file, line_buffer);
                read(line_buffer, pixel_value);
                image_mem(i) <= to_unsigned(pixel_value, 8);
            end loop;

            -- Charger le label attendu
            assert not endfile(label_file)
                report "test_labels.mem has fewer labels than expected"
                severity failure;
            readline(label_file, line_buffer);
            read(line_buffer, label_value);

            wait until rising_edge(clk);

            -- Lancer l'inférence
            start <= '1';
            wait until rising_edge(clk);
            start <= '0';

            -- Attendre le résultat, avec timeout
            for cycle in 0 to TIMEOUT_CYCLES - 1 loop
                wait until rising_edge(clk);
                if done = '1' then
                    predicted := to_integer(unsigned(prediction));

                    total_count <= total_count + 1;

                    if predicted = label_value then
                        correct_count <= correct_count + 1;
                        report "Image " & integer'image(img_idx) &
                               ": PASS (predicted=" & integer'image(predicted) &
                               ", expected=" & integer'image(label_value) & ")"
                               severity note;
                    else
                        report "Image " & integer'image(img_idx) &
                               ": FAIL (predicted=" & integer'image(predicted) &
                               ", expected=" & integer'image(label_value) & ")"
                               severity note;
                    end if;

                    exit;  -- sort de la boucle de timeout, passe à l'image suivante
                end if;

                if cycle = TIMEOUT_CYCLES - 1 then
                    report "Image " & integer'image(img_idx) & ": TIMEOUT"
                           severity warning;
                end if;
            end loop;

            wait for 2 * CLK_PERIOD;  -- petite marge avant l'image suivante

        end loop;

        -- Rapport final
        report "=================================================" severity note;
        report "TOTAL: " & integer'image(total_count) & " images" severity note;
        report "CORRECT: " & integer'image(correct_count) severity note;
        report "ACCURACY: " &
               integer'image((correct_count * 100) / total_count) & "%"
               severity note;
        report "=================================================" severity note;

        file_close(image_file);
        file_close(label_file);

        assert false
            report "Batch simulation finished successfully"
            severity failure;

    end process;

end architecture;